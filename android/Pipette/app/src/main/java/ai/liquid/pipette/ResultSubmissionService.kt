package ai.liquid.pipette

import java.io.File
import kotlin.concurrent.withLock
import org.json.JSONArray
import org.json.JSONObject

data class ResultSubmissionOutcome(val manifest: JobManifest, val submitted: Int, val errors: List<String>)

private val submitLocks = java.util.concurrent.ConcurrentHashMap<String, Any>()

/**
 * Submits a completed job's results. [JobRunner] depends on this narrow interface so tests can substitute a fake; [ResultSubmissionService] is the
 * real, batching implementation.
 */
interface ResultSubmitter {
  fun submit(manifest: JobManifest, registration: RegistrationData): ResultSubmissionOutcome
}

/**
 * Serializes local seeding against submissions: a seed landing mid-submit changes which cells count as local, and one job must not split between
 * upstream and local-only cells because the definition set moved under it. Held by the submission service itself so the Jobs UI and the runner take
 * it too, not only the headless acts.
 */
internal val LocalSeedSubmitLock = java.util.concurrent.locks.ReentrantLock()

/**
 * Whether a submission is between its identity recheck and its last record write, on any thread. The seed lock alone cannot show this: a dispatched
 * submit rechecks identity in the act and only takes the lock later, after the adapter hop, so a destructive act that only tryLocks cannot see a
 * submit that is queued behind it. Submissions mark themselves here before the recheck, destructive acts refuse while the mark is up.
 */
internal object SubmissionInFlight {
  private val active = java.util.concurrent.atomic.AtomicInteger(0)

  fun isActive(): Boolean = active.get() > 0

  fun begin() {
    active.incrementAndGet()
  }

  fun end() {
    active.decrementAndGet()
  }

  inline fun <T> mark(block: () -> T): T {
    begin()
    return try {
      block()
    } finally {
      end()
    }
  }
}

class ResultSubmissionService(
  private val storage: LocalStorage,
  private val managementClient: ManagementClient,
  private val analytics: Analytics = NoOpAnalytics,
  /** Ids of locally seeded benchmark definitions: their results stay on the device, as the CLI keeps local results local. */
  private val localBenchmarkIds: () -> Set<String> = { emptySet() },
  /** Test seam for the batch network call; production always uses [ManagementClient.submitResultBatch]. */
  private val batchSender: ((serverUrl: String, clientId: String, batch: JSONArray) -> String)? = null,
  /** Test seam for the single-cell network call; production always uses [ManagementClient.submitResult]. */
  private val cellSender: ((serverUrl: String, clientId: String, payload: String) -> String)? = null,
) : ResultSubmitter {
  /**
   * One lock per job, process wide: the runner and headless acts construct separate service instances, so an instance lock would not serialize them.
   * Held from the submission-file check through the POST and the record write, which is the whole check-then-act the duplicate POST needs.
   */
  private fun submitLockFor(jobId: String): Any = submitLocks.computeIfAbsent(jobId) { Any() }

  /**
   * Persist [manifest] without clobbering the fields the user can edit while a submit is in flight.
   *
   * This service owns `serverJobId` and nothing else, but it saves the whole manifest, and a submit spans an HTTP round trip (15s connect, 120s
   * read), so a rename or a contribute-toggle made during that window would be silently reverted by a blind overwrite. Re-adopting both from disk
   * immediately before the write keeps the last writer of *those* fields the UI, which is the only writer of them. The same discipline
   * `JobRunner.saveManifest` applies for the same reason; it matters more here now that a run submits after every cell rather than once at the end.
   */
  private fun saveManifestPreservingUserEdits(manifest: JobManifest) {
    val latest = checkNotNull(storage.loadJobManifest(manifest.jobId)) { "job was deleted" }
    manifest.title = latest.title
    manifest.contributeResults = latest.contributeResults
    storage.saveJobManifest(manifest)
  }

  override fun submit(manifest: JobManifest, registration: RegistrationData): ResultSubmissionOutcome =
    SubmissionInFlight.mark {
      LocalSeedSubmitLock.withLock {
        synchronized(submitLockFor(manifest.jobId)) { synchronized(IdentityWriteLock) { submitLocked(manifest, registration) } }
      }
    }

  @Suppress(
    "CyclomaticComplexMethod",
    "NestedBlockDepth",
    "ReturnCount",
  ) // one batch loop over cells, results and failures; the lock wrapper must not restructure it, and each early refusal is its own answer
  private fun submitLocked(manifest: JobManifest, registration: RegistrationData): ResultSubmissionOutcome {
    // Authoritative rechecks under every lock: the act recheck and the in-flight mark cannot see a delete or identity swap that completed
    // while this invocation queued, and submitting after either would resurrect the job directory or sign under a replaced key.
    val current = storage.loadRegistration()
    if (current?.clientId != registration.clientId || current?.serverUrl != registration.serverUrl) {
      return ResultSubmissionOutcome(manifest, 0, listOf("the identity changed after this invocation was accepted"))
    }
    if (storage.loadJobManifest(manifest.jobId) == null) {
      return ResultSubmissionOutcome(manifest, 0, listOf("the job was deleted after this invocation was accepted"))
    }
    var submitted = 0
    val errors = mutableListOf<String>()
    val cellIndexes = mutableListOf<Int>()
    val payloads = mutableListOf<JSONObject>()

    val localIds = localBenchmarkIds()
    manifest.cells.forEachIndexed { index, cell ->
      if (cell.runStatus != CellRunStatus.COMPLETED || cell.serverJobId != null) return@forEachIndexed

      // An acknowledgement already on disk wins, as in the single-cell path: the local skip must not strand a result the server holds.
      val existing = recordedServerJobId(storage, manifest.jobId, cell.cellId)
      if (existing != null) {
        runCatchingNonError {
            cell.serverJobId = existing
            saveManifestPreservingUserEdits(manifest)
          }
          .onSuccess { submitted += 1 }
          .onFailure { errors += "${cell.benchmarkId}: acknowledgement not recorded locally: ${it.message}" }
        return@forEachIndexed
      }

      // A locally seeded benchmark never leaves the device: its completed cells are not pending, whatever their ids look like upstream.
      if (cell.benchmarkId in localIds) return@forEachIndexed

      val dir = storage.submittablePayloadDir(manifest.jobId, cell.cellId) ?: return@forEachIndexed
      val payloadFile = File(dir, "payload.json")
      val payload = runCatchingNonError { JSONObject(payloadFile.readText()) }.getOrNull()
      if (payload == null) {
        errors += "${cell.benchmarkId}: failed to read payload"
      } else {
        cellIndexes += index
        payloads += payload
      }
    }

    submitted += submitPayloadBatches(manifest, registration, cellIndexes, payloads, errors)
    // Only when this call actually did something. Every cell here may already carry a serverJobId (a
    // re-submit of an already-uploaded job, or a run whose cells all failed), and capturing those
    // no-op passes would swamp the event with rows describing no user-visible action. Error TEXT is
    // never sent: `errors` holds server messages that embed benchmark ids and the server URL, only
    // whether any occurred.
    if (submitted > 0 || errors.isNotEmpty()) {
      analytics.capture(
        AnalyticsEvents.RESULTS_SUBMITTED,
        mapOf(AnalyticsEvents.JOB_ID to manifest.jobId, AnalyticsEvents.SUBMITTED_COUNT to submitted, AnalyticsEvents.OK to errors.isEmpty()),
      )
      // Flush immediately, because this is now the one event that fires *inside* a run. Before the
      // per-cell upload, `submit` ran once after the whole cell loop and the queue could safely be
      // left for the SDK's periodic timer; now it runs between cells, and a row left queued is a row
      // that timer can POST while the next cell is being timed. That is the exact perturbation the
      // taxonomy is built to avoid, and [AnalyticsEvents] states the obligation this discharges.
      // The flush costs nothing extra here: the upload above just did network I/O on this thread, so
      // we are already off the measurement path.
      analytics.flush()
    }
    return ResultSubmissionOutcome(manifest, submitted, errors)
  }

  /**
   * Upload the collected payloads in batches and record each outcome. Split from [submitLocked] so the selection walk and the network loop stay
   * separately readable; the accepted set is shared with the batch catch guard inside.
   */
  @Suppress(
    "CyclomaticComplexMethod",
    "NestedBlockDepth",
    "TooGenericExceptionCaught",
  ) // one batch loop over cells, results and failures; splitting the loop would scatter the per-batch accounting it keeps together
  private fun submitPayloadBatches(
    manifest: JobManifest,
    registration: RegistrationData,
    cellIndexes: List<Int>,
    payloads: List<JSONObject>,
    errors: MutableList<String>,
  ): Int {
    var submitted = 0
    // Cells the server already decided in this call (accepted, refused per item, or answered without a job_id), tracked in memory as well
    // as on disk: the batch catch guard cannot rely on the disk record alone, because a decided cell whose contained save failed has no
    // record for the guard to find, and a failed record parses back as not submitted.
    val decidedCellIds = mutableSetOf<String>()
    val effectiveBatchSize = DEFAULT_BATCH_SIZE
    var start = 0
    while (start < payloads.size) {
      val end = minOf(start + effectiveBatchSize, payloads.size)
      val batch = JSONArray()
      for (i in start until end) batch.put(payloads[i])
      try {
        val responseText = (batchSender ?: managementClient::submitResultBatch)(registration.serverUrl, registration.clientId, batch)
        val results = JSONObject(responseText).getJSONArray("results")
        if (results.length() > batch.length()) {
          errors += "Batch response carried ${results.length() - batch.length()} extra result(s)"
        }
        val seenIndexes = mutableSetOf<Int>()
        for (i in 0 until results.length()) {
          val result = results.getJSONObject(i)
          val batchIndex = result.optInt("index", -1)
          if (batchIndex !in 0 until batch.length()) {
            errors += "unknown batch item: invalid response index"
            continue
          }
          if (!seenIndexes.add(batchIndex)) {
            errors += "unknown batch item: duplicate response index"
            continue
          }
          val resultIndex = start + batchIndex
          val cell = manifest.cells[cellIndexes[resultIndex]]
          val error = result.optNullableString("error")
          if (error != null) {
            decidedCellIds += cell.cellId
            errors += "${cell.benchmarkId}: $error"
            // Contained like the acceptance save below: a failed-record write that throws must not land in the batch catch, which would
            // abort the remaining results and rewrite cells the server already decided.
            runCatchingNonError {
                checkNotNull(storage.loadJobManifest(manifest.jobId)) { "job was deleted" }
                storage.saveSubmission(CellSubmissionRecord.failed(listOf(error)), manifest.jobId, cell.cellId)
              }
              .onFailure { errors += "${cell.benchmarkId}: failure not recorded locally: ${it.message}" }
            continue
          }
          val serverJobId = result.jobIdOrNull()
          if (serverJobId == null) {
            decidedCellIds += cell.cellId
            errors += "${cell.benchmarkId}: missing job_id in response"
            continue
          }
          decidedCellIds += cell.cellId
          // Contained apart from the network catch below: the server has accepted, so a local write failure must not rewrite this cell failed.
          runCatchingNonError {
              checkNotNull(storage.loadJobManifest(manifest.jobId)) { "job was deleted" }
              storage.saveSubmission(CellSubmissionRecord.submitted(serverJobId), manifest.jobId, cell.cellId)
              cell.serverJobId = serverJobId
              saveManifestPreservingUserEdits(manifest)
            }
            .onFailure { errors += "${cell.benchmarkId}: accepted upstream but not recorded locally: ${it.message}" }
          submitted += 1
        }
        if (seenIndexes.size < batch.length()) {
          errors += "Batch response omitted ${batch.length() - seenIndexes.size} result(s)"
        }
      } catch (error: Error) {
        // A VM error is not a per-cell failure: it must not be recorded as one and then submitted past.
        throw error
      } catch (error: InterruptedException) {
        Thread.currentThread().interrupt()
        recordBatchFailure(storage, manifest, cellIndexes, decidedCellIds, start, end, error, errors)
        break
      } catch (error: Throwable) {
        recordBatchFailure(storage, manifest, cellIndexes, decidedCellIds, start, end, error, errors)
      }
      start = end
    }
    return submitted
  }

  fun submitCell(jobId: String, cellId: String, registration: RegistrationData): CellSubmissionRecord? =
    SubmissionInFlight.mark {
      LocalSeedSubmitLock.withLock {
        synchronized(submitLockFor(jobId)) { synchronized(IdentityWriteLock) { submitCellLocked(jobId, cellId, registration) } }
      }
    }

  @Suppress("ReturnCount", "TooGenericExceptionCaught") // already submitted, no payload, or the attempt record; each is its own answer
  private fun submitCellLocked(jobId: String, cellId: String, registration: RegistrationData): CellSubmissionRecord? {
    // Already acked wins, as in the batch: a local check must not clobber the record of a result the server already holds.
    recordedServerJobId(storage, jobId, cellId)?.let {
      return CellSubmissionRecord.submitted(it)
    }
    // The single-cell path keeps the same contract as the batch: a locally seeded result stays on the device. A cell whose manifest is gone
    // cannot prove it is not local, so it does not upload either.
    val manifest =
      storage.loadJobManifest(jobId)
        ?: return CellSubmissionRecord.failed(listOf("this result cannot be shown to be a remote result, so it stays on this device"))
    val cell = manifest.cells.firstOrNull { it.cellId == cellId }
    if (cell == null) {
      return saveRecord(
        CellSubmissionRecord.failed(listOf("this result cannot be shown to be a remote result, so it stays on this device")),
        jobId,
        cellId,
      )
    }
    if (cell.benchmarkId in localBenchmarkIds()) {
      return saveRecord(CellSubmissionRecord.failed(listOf("locally seeded results stay on this device")), jobId, cellId)
    }
    val current = storage.loadRegistration()
    if (current?.clientId != registration.clientId || current?.serverUrl != registration.serverUrl) {
      return saveRecord(CellSubmissionRecord.failed(listOf("the identity changed after this invocation was accepted")), jobId, cellId)
    }
    val dir = storage.submittablePayloadDir(jobId, cellId) ?: return null
    return postSingleCell(jobId, cellId, registration, dir)
  }

  @Suppress("TooGenericExceptionCaught")
  private fun postSingleCell(jobId: String, cellId: String, registration: RegistrationData, dir: File): CellSubmissionRecord =
    try {
      val payload = File(dir, "payload.json").readText()
      val response = JSONObject((cellSender ?: managementClient::submitResult)(registration.serverUrl, registration.clientId, payload))
      val serverJobId = response.jobIdOrNull()
      // No job_id means no acknowledgement to record: the batch arm treats the same response as an error, and inventing one from the cell id
      // would strand the cell as submitted under an id no server row carries.
      if (serverJobId == null) {
        saveRecord(CellSubmissionRecord.failed(listOf("missing job_id in response")), jobId, cellId)
      } else {
        // The server holds the result, so the record says submitted even when the local save fails: writing failed here would re-upload it.
        saveRecord(CellSubmissionRecord.submitted(serverJobId), jobId, cellId)
      }
    } catch (error: Error) {
      throw error
    } catch (error: InterruptedException) {
      Thread.currentThread().interrupt()
      saveRecord(CellSubmissionRecord.failed(listOf(error.message ?: error.javaClass.simpleName)), jobId, cellId)
    } catch (error: Throwable) {
      saveRecord(CellSubmissionRecord.failed(listOf(error.message ?: error.javaClass.simpleName)), jobId, cellId)
    }

  /** A record save that cannot throw: the record is the answer whether or not it landed, and a throwing save must not replace its reason. */
  private fun saveRecord(record: CellSubmissionRecord, jobId: String, cellId: String): CellSubmissionRecord {
    if (storage.loadJobManifest(jobId) != null) {
      runCatchingNonError { storage.saveSubmission(record, jobId, cellId) }
    }
    return record
  }

  /**
   * The server job id a response carries, or null when it carries none. Kind checked like the identity bundle decode: a numeric, boolean or
   * structured `job_id` is not an acknowledgement, and neither is a blank string, because every reader here treats blank as absent.
   */
  private fun JSONObject.jobIdOrNull(): String? = (opt("job_id") as? String)?.takeIf { it.isNotBlank() }

  companion object {
    private const val DEFAULT_BATCH_SIZE = 1000
  }
}

/** The server job id recorded for a cell, or null when its record is absent, failed, or carries a blank id. */
private fun recordedServerJobId(storage: LocalStorage, jobId: String, cellId: String): String? =
  storage.loadSubmission(jobId, cellId)?.takeIf { it.status == "submitted" }?.serverJobId?.takeIf { it.isNotBlank() }

/** Record a failed batch for the cells the server has not already decided, keeping decided cells at their decided outcome. */
private fun recordBatchFailure(
  storage: LocalStorage,
  manifest: JobManifest,
  cellIndexes: List<Int>,
  decidedCellIds: Set<String>,
  start: Int,
  end: Int,
  error: Throwable,
  errors: MutableList<String>,
) {
  val jobPresent = storage.loadJobManifest(manifest.jobId) != null
  for (resultIndex in start until end) {
    val cell = manifest.cells[cellIndexes[resultIndex]]
    if (cell.cellId in decidedCellIds || recordedServerJobId(storage, manifest.jobId, cell.cellId) != null) continue
    val message = "batch submit failed: ${error.message ?: error.javaClass.simpleName}"
    errors += "${cell.benchmarkId}: $message"
    if (jobPresent) {
      runCatchingNonError { storage.saveSubmission(CellSubmissionRecord.failed(listOf(message)), manifest.jobId, cell.cellId) }
    }
  }
}

internal inline fun <T> runCatchingNonError(block: () -> T): Result<T> = runCatching(block).onFailure { if (it is Error) throw it }
