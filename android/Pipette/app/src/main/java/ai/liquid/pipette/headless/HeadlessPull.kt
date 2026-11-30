package ai.liquid.pipette.headless

import ai.liquid.pipette.LocalStorage
import ai.liquid.pipette.Model
import ai.liquid.pipette.ModelProvisioning
import java.io.File
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.Executors

/**
 * Fetches weights for `models-pull` the way a run fetches them: off the main thread, with the foreground service held for the duration.
 *
 * ## Why this exists rather than a call in the activity
 *
 * The first version called `ModelProvisioner.ensureWeights` straight from `HeadlessRunActivity.onCreate`, and on a device it deadlocked: no bytes
 * landed, not even a `.part`, and the verb never returned. `ensureWeights` blocks until the transfer completes, and the transfer is a WorkManager job
 * that runs **in this same process**, so blocking the main thread stops the work being waited on. It would have sat there until the provisioner's
 * one-hour deadline. The control that proved it: the same coordinate through `verb=run`, which drives the same provisioner from `JobRunner`'s
 * executor, fetched 149 MB in under 40 seconds.
 *
 * `ModelProvisioner`'s own doc states the expectation this broke, that it "runs on the same thread that already blocks for the length of an
 * inference", meaning the runner's executor and not the main thread.
 *
 * ## The arrangement is the runner's, because the problem is the runner's
 *
 * `JobOrchestratorService` holds a foreground notification and runs nothing; work happens on a background thread in the main process while the
 * service keeps that process out of the cached bucket. A pull needs exactly that: the activity finishes immediately, so without the hold the process
 * has no foreground component and the platform is free to reclaim it mid-transfer.
 *
 * The hold is released in a `finally`, so a failed or thrown fetch cannot leave a permanent notification behind.
 *
 * Dispatch goes through one bounded executor, and a coordinate already in flight refuses a second pull: repeated invocations otherwise spawn one
 * polling thread each for the same bytes, all waiting on one transfer.
 */
object HeadlessPull {

  /**
   * Bounded dispatch for pulls. Two workers: a weights fetch and its projector wait on one transfer, and headless pulls are provisioning, not load.
   */
  private val executor = Executors.newFixedThreadPool(2) { work -> Thread(work, "headless-models-pull").apply { isDaemon = true } }

  /** Coordinates with a pull already running, by weights path. A second pull for one of these reports instead of duplicating the wait. */
  private val inFlight = ConcurrentHashMap.newKeySet<String>()

  /**
   * Start fetching what [ref] names, and report through [log] when it finishes.
   *
   * [log] is called from the background thread after the caller's invocation has already ended, so it must not close over an Activity. The lines it
   * emits carry the same tag and prefix as everything else on this surface, which is what lets a fleet script wait for the completion line.
   *
   * [start] is how the work is dispatched, a parameter so a test runs it inline instead of racing a thread.
   */
  @Suppress("TooGenericExceptionCaught") // a throwing hold or dispatcher must still release the hold and the in-flight key
  fun begin(
    ref: Model,
    spelling: String,
    provisioner: ModelProvisioning,
    hold: (Boolean) -> Unit,
    log: (String) -> Unit,
    start: (() -> Unit) -> Unit = { work ->
      executor.execute {
        try {
          work()
        } finally {
          Thread.interrupted()
        }
      }
    },
    onAccepted: () -> Unit = {},
  ): Boolean {
    val key = weightsKey(ref)
    if (!inFlight.add(key)) {
      return false
    }
    // The key goes in before the hold, so a hold that throws must give it back: the set is process lived, and a leaked key refuses this coordinate
    // until restart.
    try {
      onAccepted()
      hold(true)
    } catch (error: Throwable) {
      inFlight.remove(key)
      throw error
    }
    var scheduled = false
    try {
      start {
        try {
          pullLines(ref, spelling, provisioner).forEach(log)
        } finally {
          inFlight.remove(key)
          hold(false)
        }
      }
      scheduled = true
    } finally {
      if (!scheduled) {
        inFlight.remove(key)
        hold(false)
      }
    }
    return true
  }

  /**
   * The completion lines for one pull. Weights first, on their own: a projector failure must not discard a landed weights fetch, since re-fetching
   * the large half to recover the small one is the whole cost of the pair. Each FETCHED line verifies the file it names, so a missing or empty file
   * reports as a failure here rather than as readiness the next run cannot load.
   */
  @Suppress("TooGenericExceptionCaught", "ReturnCount") // one return per half outcome; any provisioner throw must still report and release the hold
  private fun pullLines(ref: Model, spelling: String, provisioner: ModelProvisioning): List<String> {
    val weights =
      try {
        provisioner.ensureWeights(ref).getOrThrow()
      } catch (error: Throwable) {
        rethrowFatalOrRestoreInterrupt(error)
        return listOf("FAILED models-pull: ${HeadlessAct.reason(error)}")
      }
    val lines = mutableListOf<String>()
    try {
      lines += fetchedLine("FETCHED model='$spelling'", weights)
    } catch (error: Throwable) {
      rethrowFatalOrRestoreInterrupt(error)
      return listOf("FAILED models-pull: ${HeadlessAct.reason(error)}")
    }
    val projector =
      try {
        provisioner.ensureMmproj(ref)
      } catch (error: Throwable) {
        rethrowFatalOrRestoreInterrupt(error)
        lines += "FAILED models-pull mmproj: ${HeadlessAct.reason(error)}"
        return lines
      }
    if (projector != null) {
      try {
        lines += fetchedLine("FETCHED mmproj", projector.getOrThrow())
      } catch (error: Throwable) {
        rethrowFatalOrRestoreInterrupt(error)
        lines += "FAILED models-pull mmproj: ${HeadlessAct.reason(error)}"
      }
    }
    return lines
  }

  internal fun rethrowFatalOrRestoreInterrupt(error: Throwable) {
    if (error is Error) throw error
    if (error is InterruptedException) Thread.currentThread().interrupt()
  }

  /** One FETCHED line, checked against the disk it claims: the file must exist and hold bytes. */
  private fun fetchedLine(prefix: String, path: String): String {
    val file = File(path)
    check(file.isFile && file.length() > 0L) { "provisioner returned missing weights at $path" }
    return "$prefix path=$path bytes=${file.length()}"
  }

  /** The in-flight key: the weights coordinate, which is what two pulls for one model contend on. */
  private fun weightsKey(ref: Model): String =
    when (ref) {
      is Model.GgufText -> LocalStorage.modelRelativePath(ref.model.repo.reference, ref.model.filename.toString())
      is Model.GgufVision -> LocalStorage.modelRelativePath(ref.model.repo.reference, ref.model.filename.toString())
    }
}
