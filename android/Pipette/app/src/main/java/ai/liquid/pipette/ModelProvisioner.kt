package ai.liquid.pipette

import java.io.File

/**
 * What [JobRunner] needs of the provisioning layer, so its tests can drive the four arms without WorkManager, a network, or a Context.
 *
 * A seam rather than the concrete class for the same reason `isOnline` is injected there: the runner's suite is hermetic, and the interesting cases
 * here are the ones a real downloader is least able to produce on demand.
 */
interface ModelProvisioning {
  fun ensureWeights(ref: Model, onStatus: (String) -> Unit = {}, isCancelled: () -> Boolean = { false }): Result<String>

  fun ensureMmproj(ref: Model, onStatus: (String) -> Unit = {}, isCancelled: () -> Boolean = { false }): Result<String>?
}

/**
 * Puts a cell's weights on disk before the cell runs, from the coordinate the cell names ([JobCell.modelRef]).
 *
 * The Android counterpart of iOS `Artifacts/Ensure.swift` (`ensureModel`), which `RunCell.prepare` calls before every cell. Until this existed a cell
 * whose file was absent failed outright, which is why a run could only ever name a model somebody had already downloaded through the Models tab, and
 * why the headless surface refused `model=` at all.
 *
 * Blocking on purpose. [JobRunner] drives its cells on a single-thread executor in the MAIN process (`AndroidManifest.xml` puts
 * `JobOrchestratorService` there, and only `BenchmarkActivity`/`PipetteBenchmarkService` in `:benchmark`), so this runs on the same thread that
 * already blocks for the length of an inference. There is no process boundary between the runner and the downloader.
 *
 * ## Why it polls rather than taking a callback
 *
 * [DownloadCoordinator.enqueueDownload] offers `onComplete`/`onFailure`, but [DownloadRegistry] holds exactly ONE callback slot per key and
 * `setCallbacks` overwrites it. Registering here would silently take the slot the Models screen is using for its progress row, so a user watching a
 * download would see it stop moving. Polling the state the worker already persists costs a `SharedPreferences` read per second and steals nothing.
 *
 * It also survives a transfer this provisioner did not start: the four arms below include a download already in flight (the user began it from the
 * Models tab, or a previous cell in this same run needed the same weights) and one left `paused` by a process death, which is the case iOS had to fix
 * separately in PIP-490 once its headless runs started hitting it.
 */
class ModelProvisioner(
  /** `LocalStorage.resolveModelPath`. A function rather than the store, because that one call is all of it this needs. */
  private val resolvePath: (String) -> String?,
  private val downloads: Downloads,
  /** The persisted transfer rows, re-read each poll: the worker updates them from another thread and a snapshot would never see the change. */
  private val records: () -> List<DownloadStore.Record>,
  private val isOnline: () -> Boolean,
  private val deadlineMillis: Long = DEFAULT_DEADLINE_MILLIS,
  /** Length of a resolved file, consulted for the present check: a 0-byte file is a truncated write, not a model. Seam so tests stay hermetic. */
  private val fileLength: (String) -> Long = { File(it).length() },
  /**
   * Path of a truncated (0-byte) destination file for a key, or null when none sits there. Deleted before enqueue, whose destination check refuses an
   * existing file.
   */
  private val truncatedDestination: (String) -> String? = { null },
  private val polling: Polling = Polling(),
) : ModelProvisioning {
  /** The poll loop's clock seams, grouped so the constructor stays within the parameter budget. */
  class Polling(
    val pollMillis: Long = DEFAULT_POLL_MILLIS,
    val sleep: (Long) -> Unit = { Thread.sleep(it) },
    val now: () -> Long = { System.currentTimeMillis() },
  )

  /**
   * The two things this asks of the download layer, so its own suite needs no WorkManager and no Context.
   *
   * [DownloadCoordinator] satisfies it through an adapter at the construction site rather than by implementing it directly: the coordinator is the
   * app's download API and should not grow a second, narrower identity just because one caller wants less of it.
   */
  interface Downloads {
    fun resume(key: String)

    fun enqueue(url: String, repo: String?)
  }

  /**
   * Ensure the weights [ref] names are on disk, returning their resolved absolute path.
   *
   * Weights and projector are separate entry points rather than one call returning a pair, because [JobRunner] resolves `modelPath` and `mmprojPath`
   * at two sites with two different failure messages, and a pair would have to be taken apart to reach them. It also means a vision pair left
   * half-fetched completes only the half that is missing, which is worth more than it sounds: the two share a repo but not a size, and re-fetching
   * the multi-gigabyte half to recover the small one would be the whole cost of the cell.
   */
  override fun ensureWeights(ref: Model, onStatus: (String) -> Unit, isCancelled: () -> Boolean): Result<String> = contain {
    when (ref) {
      is Model.GgufText -> ensureOne(ref.model.repo, ref.model.filename, onStatus, isCancelled)
      is Model.GgufVision -> ensureOne(ref.model.repo, ref.model.filename, onStatus, isCancelled)
    }
  }

  /** Ensure the projector a vision [ref] names, or null when [ref] names none. */
  override fun ensureMmproj(ref: Model, onStatus: (String) -> Unit, isCancelled: () -> Boolean): Result<String>? =
    when (ref) {
      is Model.GgufText -> null
      is Model.GgufVision -> contain { ensureOne(ref.model.repo, ref.model.mmprojFilename, onStatus, isCancelled) }
    }

  /** Every seam throw becomes the Result failure the contract promises; nothing escapes to the runner before its per-cell try. */
  @Suppress("TooGenericExceptionCaught") // the Result failure is the handling, for every seam
  private fun contain(block: () -> Result<String>): Result<String> =
    try {
      block()
    } catch (error: Error) {
      throw error
    } catch (error: Throwable) {
      Result.failure(error)
    }

  /** One lock per coordinate, held across the presence check and the enqueue so two callers cannot both start the same transfer. */
  private val keyLocks = java.util.concurrent.ConcurrentHashMap<String, Any>()

  private fun lockFor(key: String): Any = keyLocks.computeIfAbsent(key) { Any() }

  /**
   * Ensure one file, returning its resolved absolute path.
   *
   * The four arms, in the order they are checked:
   * 1. already on disk, which is every cell after the first that names the same model,
   * 2. left `paused`, which is resumed rather than reported as terminal,
   * 3. in flight, which is waited on rather than re-enqueued (and could not be re-enqueued: `enqueueDownload` rejects a duplicate),
   * 4. absent, which is enqueued.
   */
  @Suppress("ReturnCount") // the already-present arm and the two ways starting a transfer fails, each returning its own reason
  private fun ensureOne(repo: HfRepo, filename: GgufFilename, onStatus: (String) -> Unit, isCancelled: () -> Boolean): Result<String> {
    if (isCancelled()) return Result.failure(IllegalStateException("The download for $filename was cancelled"))
    val relative = LocalStorage.modelRelativePath(repo.reference, filename.toString())
    val key = relative
    // Check and enqueue under one per-key lock: two callers that both observe no record otherwise race into enqueue, and the loser fails with
    // already downloading instead of joining the transfer the winner started. The wait itself stays outside the lock so a joiner polls, not blocks.
    synchronized(lockFor(key)) {
      if (isCancelled()) return Result.failure(IllegalStateException("The download for $filename was cancelled"))
      resolvePath(relative)?.let { path ->
        // A 0-byte file is a truncated write, not a present model: delete it and fall through to the fetch, matching what resolve promised.
        if (fileLength(path) > 0L) return Result.success(path)
        File(path).delete()
      }
      // The resolver reads a truncated destination as absent, so the branch above never sees it; delete it here or the enqueue refuses it.
      truncatedDestination(key)?.let { File(it).delete() }
      val existing = records().firstOrNull { it.key == key }
      when {
        existing?.state == DownloadWorker.STATE_PAUSED -> {
          onStatus("Resuming ${filename}")
          runCatchingNonError { downloads.resume(key) }
            .getOrElse {
              return Result.failure(IllegalStateException("Could not resume the download for $filename: ${it.message}"))
            }
        }
        existing?.state == DownloadWorker.STATE_FAILED -> {
          // A row this run has not tried yet, left failed by an earlier attempt. Resume rather than refuse: the reason it failed (no network, a
          // full disk) is usually gone by the time a new run starts, and refusing would strand the device on a stale record until someone opened
          // the app. A genuine repeat failure lands in the poll below and reports there.
          onStatus("Retrying ${filename}")
          runCatchingNonError { downloads.resume(key) }
            .getOrElse {
              return Result.failure(IllegalStateException("Could not resume the download for $filename: ${it.message}"))
            }
        }
        existing != null -> onStatus("Waiting for ${filename}")
        else -> {
          onStatus("Downloading $filename")
          // Through the coordinator's own parser rather than composing a URL here: it owns the `org/repo[@revision]/file.gguf` form AND the
          // per-segment URL encoding, and a second spelling of the second one would quietly break on the first filename that needs escaping.
          val parsed = runCatchingNonError { DownloadCoordinator.parseDownloadInput("${repo.reference}/$filename") }
          val input =
            parsed.getOrElse {
              return Result.failure(IllegalStateException("Could not resolve a download URL for $filename: ${it.message}"))
            }
          runCatchingNonError { downloads.enqueue(input.url, input.repo) }
            .onFailure {
              resolvePath(relative)
                ?.takeIf { path -> fileLength(path) > 0L }
                ?.let { path ->
                  return Result.success(path)
                }
              // A record that appeared since the check means another caller won the race outside this provisioner: join its transfer below.
              if (records().none { it.key == key }) {
                return Result.failure(IllegalStateException("Could not start the download for $filename: ${it.message}"))
              }
            }
        }
      }
    }
    return await(key, filename, onStatus, isCancelled)
  }

  /**
   * Wait for the transfer under [key] to reach a terminal state.
   *
   * Terminal is read off what the worker persists, not off a callback: a cleared record with the file present is success (`DownloadWorker` clears the
   * record and then fires `onComplete`), and `STATE_FAILED` is failure. Everything else (`queued`, `running`, `waiting_network`) is still working.
   *
   * `waiting_network` is only patience while the device is online, because WorkManager's backoff genuinely does re-run the transfer. Offline it is a
   * wait with no end, so it reports immediately instead of holding the run to the deadline. iOS draws the same distinction, and had to add
   * `hasReading` to its reachability seam to draw it correctly at launch.
   */
  @Suppress("TooGenericExceptionCaught") // every seam throw becomes this call's failure; the Result contract is the handling
  private fun await(key: String, filename: GgufFilename, onStatus: (String) -> Unit, isCancelled: () -> Boolean): Result<String> =
    try {
      awaitLoop(key, filename, onStatus, isCancelled)
    } catch (error: InterruptedException) {
      // Restore the flag the sleep consumed, so the runner thread still learns it was interrupted after reporting this cell failed.
      Thread.currentThread().interrupt()
      Result.failure(IllegalStateException("The download for $filename was interrupted"))
    } catch (error: Error) {
      throw error
    } catch (error: Throwable) {
      Result.failure(error)
    }

  @Suppress("ReturnCount") // one return per terminal state; a single exit would need a sentinel to say which one was reached
  private fun awaitLoop(key: String, filename: GgufFilename, onStatus: (String) -> Unit, isCancelled: () -> Boolean): Result<String> {
    val started = polling.now()
    while (true) {
      // Observed every poll: a cancel during a fetch must free the runner thread promptly, not at the transfer end or the deadline.
      if (isCancelled()) return Result.failure(IllegalStateException("The download for $filename was cancelled"))
      val record = records().firstOrNull { it.key == key }
      val resolved = resolvePath(key)
      when {
        // Present wins over any record state: the bytes are what the cell needs, and a row that has not been cleared yet is bookkeeping. A 0-byte
        // file is not present; it is a truncated write the poll must not bless.
        resolved != null && fileLength(resolved) > 0L -> return Result.success(resolved)
        record == null -> return Result.failure(IllegalStateException("The download for $filename ended without producing a file"))
        record.state == DownloadWorker.STATE_FAILED ->
          return Result.failure(IllegalStateException("The download for $filename failed. Retry it from the Models tab."))
        record.state == DownloadWorker.STATE_WAITING_NETWORK && !isOnline() ->
          return Result.failure(IllegalStateException("$filename is waiting for a network this device does not have"))
        polling.now() - started > deadlineMillis ->
          return Result.failure(
            IllegalStateException("The download for $filename did not finish within ${deadlineMillis / MILLIS_PER_MINUTE} minutes")
          )
        else -> {
          onStatus("Downloading $filename")
          polling.sleep(polling.pollMillis)
        }
      }
    }
  }

  companion object {
    /**
     * How long one file may take before the cell gives up.
     *
     * Generous because the thing being waited on is a multi-gigabyte transfer over whatever connection a bench device happens to have, and a cell
     * failed for impatience costs the whole run. It bounds only a transfer that is neither progressing nor failing, since a real failure and a
     * confirmed-offline wait both report immediately above.
     */
    const val DEFAULT_DEADLINE_MILLIS = 60L * 60L * 1000L

    /** Cheap: one `SharedPreferences` read and one `File.exists`, against a transfer measured in minutes. */
    const val DEFAULT_POLL_MILLIS = 1_000L

    /** Only to render the deadline in the message a failure carries. */
    private const val MILLIS_PER_MINUTE = 60_000L
  }
}
