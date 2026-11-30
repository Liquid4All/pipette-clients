package ai.liquid.pipette.headless

import ai.liquid.pipette.CellRunStatus
import ai.liquid.pipette.FakeAead
import ai.liquid.pipette.IdentityBundle
import ai.liquid.pipette.LocalSeedSubmitLock
import ai.liquid.pipette.LocalStorage
import ai.liquid.pipette.Model
import ai.liquid.pipette.ResultSubmissionOutcome
import ai.liquid.pipette.Secrets
import ai.liquid.pipette.SubmissionInFlight
import androidx.test.core.app.ApplicationProvider
import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

/**
 * The seed lock refusals of the destructive acts, split out of [HeadlessActTest] because the combined class outgrew the LargeClass budget.
 *
 * A submission holds [LocalSeedSubmitLock] for its whole upload, so deleting a job or a result, or resetting the identity, must refuse while it is
 * held rather than delete state the in-flight submission then recreates or signs against. The lock is reentrant, so the tests hold it on a separate
 * thread: the acting thread would simply re-take it and the refusal would never fire.
 */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34], application = android.app.Application::class)
class HeadlessActLockRefusalTest {

  private val storage by lazy { LocalStorage(ApplicationProvider.getApplicationContext()) }

  private val secrets by lazy { Secrets(ApplicationProvider.getApplicationContext(), FakeAead()) }

  /** Run operations the fake was asked for; these tests never expect one, but the fake records rather than ignores. */
  private val resumed = mutableListOf<String>()
  private val retried = mutableListOf<String>()

  private fun tools() =
    HeadlessAct.Tools(
      storage = storage,
      secrets = secrets,
      runs =
        object : HeadlessAct.Runs {
          override fun resume(jobId: String) {
            resumed += jobId
          }

          override fun retryFailed(jobId: String) {
            retried += jobId
          }
        },
      pulls = HeadlessAct.Pulls { _: Model, _: String -> true },
      externalFilesDir = null,
    )

  @org.junit.After
  fun tearDown() {
    ai.liquid.pipette.BenchmarkCatalog.load(ai.liquid.pipette.fakes.InMemoryBenchmarkStore())
  }

  private fun perform(outcome: HeadlessMutate.Outcome, verb: String) = HeadlessAct.perform(outcome, tools(), verb)

  /** Holds the seed lock on another thread for the duration of [block]. */
  private fun withSeedLockHeld(block: () -> Unit) {
    val locked = CountDownLatch(1)
    val release = CountDownLatch(1)
    val holder = Thread {
      LocalSeedSubmitLock.lock()
      try {
        locked.countDown()
        release.await(30, TimeUnit.SECONDS)
      } finally {
        LocalSeedSubmitLock.unlock()
      }
    }
    holder.isDaemon = true
    holder.start()
    try {
      assertTrue(locked.await(5, TimeUnit.SECONDS))
      block()
    } finally {
      release.countDown()
      holder.join(5000)
      if (holder.isAlive) holder.interrupt()
    }
  }

  /** While a submission holds the seed lock, deleting its job refuses and deletes nothing. */
  @Test
  fun deletingAJobRefusesWhileASubmissionIsInFlight() {
    val dir = storage.jobDir("job-1").apply { mkdirs() }
    File(dir, "manifest.json").writeText("{}")

    withSeedLockHeld {
      val report = perform(HeadlessMutate.Outcome.DeleteJob("job-1"), "job-rm")

      assertEquals(HeadlessRunActivity.EXIT_FAILURE, report.exit)
      assertTrue(report.lines.single(), report.lines.single().startsWith("REFUSED a submission is in flight"))
      assertTrue(dir.exists())
    }
  }

  /** The same refusal guards deleting a single result, whose record an in-flight submission would recreate. */
  @Test
  fun deletingAResultRefusesWhileASubmissionIsInFlight() {
    storage.ensureCellArtifactsDir("job-1", "cell-0")
    storage.cellPayloadFile("job-1", "cell-0").writeText("{}")

    withSeedLockHeld {
      val report = perform(HeadlessMutate.Outcome.DeleteResult("job-1", "cell-0"), "results-delete")

      assertEquals(HeadlessRunActivity.EXIT_FAILURE, report.exit)
      assertTrue(report.lines.single(), report.lines.single().startsWith("REFUSED a submission is in flight"))
      assertTrue(storage.cellPayloadFile("job-1", "cell-0").exists())
    }
  }

  /** The in-flight registry alone refuses all five destructive or identity acts, even with the seed lock free. */
  @Test
  fun theInFlightRegistryRefusesDeletesResetAndImport() {
    val dir = storage.jobDir("job-1").apply { mkdirs() }
    File(dir, "manifest.json").writeText("{}")
    storage.ensureCellArtifactsDir("job-1", "cell-0")
    storage.cellPayloadFile("job-1", "cell-0").writeText("{}")
    val existingKey = HeadlessTestFixtures.privateKeyHex(fill = 77)
    val existingReg = HeadlessTestFixtures.registration()
    assertEquals(Secrets.KeyReplacement.REPLACED, secrets.replacePrivateKeyHex(existingKey.value, expected = null))
    storage.saveRegistration(existingReg)
    val bundle =
      IdentityBundle(
        privateKeyHex = HeadlessTestFixtures.privateKeyHex(),
        registration = HeadlessTestFixtures.registration(),
        userToken = "hf_user",
        modelTokenCount = 0,
      )

    SubmissionInFlight.begin()
    try {
      val job = perform(HeadlessMutate.Outcome.DeleteJob("job-1"), "job-rm")
      assertEquals(HeadlessRunActivity.EXIT_FAILURE, job.exit)
      assertTrue(job.lines.single(), job.lines.single().startsWith("REFUSED a submission is in flight"))

      val result = perform(HeadlessMutate.Outcome.DeleteResult("job-1", "cell-0"), "results-delete")
      assertEquals(HeadlessRunActivity.EXIT_FAILURE, result.exit)
      assertTrue(result.lines.single(), result.lines.single().startsWith("REFUSED a submission is in flight"))

      val reset =
        perform(
          HeadlessMutate.Outcome.ResetIdentity(
            clientId = existingReg.clientId,
            serverUrl = existingReg.serverUrl,
            remoteBenchmarks = 0,
            unsubmitted = 0,
          ),
          "auth-reset",
        )
      assertEquals(HeadlessRunActivity.EXIT_FAILURE, reset.exit)
      assertTrue(reset.lines.single(), reset.lines.single().startsWith("REFUSED a submission is in flight"))

      val imported = perform(HeadlessMutate.Outcome.ImportIdentity(bundle, observedKey = existingKey, forced = false), "auth-import")
      assertEquals(HeadlessRunActivity.EXIT_FAILURE, imported.exit)
      assertTrue(imported.lines.single(), imported.lines.single().startsWith("REFUSED a submission is in flight"))

      val rerun = perform(HeadlessMutate.Outcome.RerunJob("job-1", HeadlessMutate.RunScope.CANCELLED, setOf("c")), "job-run")
      assertEquals(HeadlessRunActivity.EXIT_FAILURE, rerun.exit)
      assertTrue(rerun.lines.single(), rerun.lines.single().startsWith("REFUSED a submission is in flight"))
    } finally {
      SubmissionInFlight.end()
    }
    assertTrue(dir.exists())
    assertTrue(storage.cellPayloadFile("job-1", "cell-0").exists())
    assertEquals(existingKey.value, secrets.exportPrivateKeyHex())
    assertEquals(existingReg, storage.loadRegistration())
    assertTrue(resumed.isEmpty())
    assertTrue(retried.isEmpty())
  }

  /** While a submission holds the seed lock, rerunning a job or importing an identity refuses and mutates nothing. */
  @Test
  fun rerunningAndImportingRefuseWhileASubmissionIsInFlight() {
    val bundle =
      IdentityBundle(
        privateKeyHex = HeadlessTestFixtures.privateKeyHex(),
        registration = HeadlessTestFixtures.registration(),
        userToken = "hf_user",
        modelTokenCount = 0,
      )
    withSeedLockHeld {
      val cancelled = perform(HeadlessMutate.Outcome.RerunJob("job-1", HeadlessMutate.RunScope.CANCELLED, setOf("c")), "job-run")
      assertEquals(HeadlessRunActivity.EXIT_FAILURE, cancelled.exit)
      assertTrue(cancelled.lines.single(), cancelled.lines.single().startsWith("REFUSED a submission is in flight"))

      val failed = perform(HeadlessMutate.Outcome.RerunJob("job-1", HeadlessMutate.RunScope.FAILED, setOf("c")), "job-retry")
      assertEquals(HeadlessRunActivity.EXIT_FAILURE, failed.exit)
      assertTrue(failed.lines.single(), failed.lines.single().startsWith("REFUSED a submission is in flight"))

      val imported = perform(HeadlessMutate.Outcome.ImportIdentity(bundle, observedKey = null, forced = false), "auth-import")
      assertEquals(HeadlessRunActivity.EXIT_FAILURE, imported.exit)
      assertTrue(imported.lines.single(), imported.lines.single().startsWith("REFUSED a submission is in flight"))
    }
    assertTrue(resumed.isEmpty())
    assertTrue(retried.isEmpty())
    assertEquals(null, secrets.exportPrivateKeyHex())
    assertEquals(null, storage.loadRegistration())
  }

  /**
   * `job-submit` and registered `sync` hold [SubmissionInFlight] across their catalog and submission work, `catalogOnly` and unregistered `sync`
   * leave the mark down, and a VM [Error] thrown inside `sync` aborts remaining manifests and rethrows.
   */
  @Test
  fun submitJobAndSyncMarkInFlightAndRethrowVmErrors() {
    val reg = HeadlessTestFixtures.registration()
    storage.saveRegistration(reg)
    val first = HeadlessTestFixtures.manifest("job-1", cells = listOf(CellRunStatus.COMPLETED))
    val second = HeadlessTestFixtures.manifest("job-2", cells = listOf(CellRunStatus.COMPLETED))

    var submitActive = false
    val submitTools =
      tools()
        .copy(
          submits =
            HeadlessAct.Submits { m, _ ->
              submitActive = SubmissionInFlight.isActive()
              ResultSubmissionOutcome(m, 1, emptyList())
            }
        )
    val submitReport = HeadlessAct.perform(HeadlessMutate.Outcome.SubmitJob(first, reg), submitTools, "job-submit")
    assertEquals(HeadlessRunActivity.EXIT_OK, submitReport.exit)
    assertTrue(submitActive)
    assertFalse(SubmissionInFlight.isActive())

    var catalogActive = false
    var syncSubmitActive = false
    val syncTools =
      tools()
        .copy(
          syncsCatalog =
            HeadlessAct.SyncsCatalog {
              catalogActive = SubmissionInFlight.isActive()
              2
            },
          submits =
            HeadlessAct.Submits { m, _ ->
              syncSubmitActive = SubmissionInFlight.isActive()
              ResultSubmissionOutcome(m, 1, emptyList())
            },
        )
    val syncReport =
      HeadlessAct.perform(HeadlessMutate.Outcome.Sync(serverUrl = reg.serverUrl, manifests = listOf(first), registration = reg), syncTools, "sync")
    assertEquals(HeadlessRunActivity.EXIT_OK, syncReport.exit)
    assertTrue(catalogActive)
    assertTrue(syncSubmitActive)
    assertFalse(SubmissionInFlight.isActive())

    var catalogOnlyActive = true
    val catalogOnlyTools =
      tools()
        .copy(
          syncsCatalog =
            HeadlessAct.SyncsCatalog {
              catalogOnlyActive = SubmissionInFlight.isActive()
              1
            }
        )
    HeadlessAct.perform(
      HeadlessMutate.Outcome.Sync(serverUrl = reg.serverUrl, manifests = emptyList(), registration = reg, catalogOnly = true),
      catalogOnlyTools,
      "sync",
    )
    assertFalse(catalogOnlyActive)

    var unregisteredActive = true
    HeadlessAct.perform(
      HeadlessMutate.Outcome.Sync(serverUrl = reg.serverUrl, manifests = emptyList(), registration = null),
      tools()
        .copy(
          syncsCatalog =
            HeadlessAct.SyncsCatalog {
              unregisteredActive = SubmissionInFlight.isActive()
              1
            }
        ),
      "sync",
    )
    assertFalse(unregisteredActive)

    var errorCalls = 0
    val errorTools =
      tools()
        .copy(
          syncsCatalog = HeadlessAct.SyncsCatalog { 1 },
          submits =
            HeadlessAct.Submits { _, _ ->
              errorCalls += 1
              throw AssertionError("vm error during sync")
            },
        )
    val thrown =
      runCatching {
          HeadlessAct.perform(
            HeadlessMutate.Outcome.Sync(serverUrl = reg.serverUrl, manifests = listOf(first, second), registration = reg),
            errorTools,
            "sync",
          )
        }
        .exceptionOrNull()
    assertTrue(thrown is AssertionError)
    assertEquals(1, errorCalls)
    assertFalse(SubmissionInFlight.isActive())
  }

  @Test
  fun syncRestoresInterruptFlagAndSkipsSubmissionsWhenCatalogPullIsInterrupted() {
    val reg = HeadlessTestFixtures.registration()
    storage.saveRegistration(reg)
    val first = HeadlessTestFixtures.manifest("job-1", cells = listOf(CellRunStatus.COMPLETED))
    val second = HeadlessTestFixtures.manifest("job-2", cells = listOf(CellRunStatus.COMPLETED))
    var interruptedSubmitCalls = 0
    val interruptedTools =
      tools()
        .copy(
          syncsCatalog = HeadlessAct.SyncsCatalog { throw InterruptedException("catalog interrupted") },
          submits =
            HeadlessAct.Submits { m, _ ->
              interruptedSubmitCalls += 1
              ResultSubmissionOutcome(m, 1, emptyList())
            },
        )
    try {
      val interruptedReport =
        HeadlessAct.perform(
          HeadlessMutate.Outcome.Sync(serverUrl = reg.serverUrl, manifests = listOf(first, second), registration = reg),
          interruptedTools,
          "sync",
        )
      assertEquals(HeadlessRunActivity.EXIT_FAILURE, interruptedReport.exit)
      assertTrue(Thread.currentThread().isInterrupted)
    } finally {
      Thread.interrupted()
    }
    assertEquals(0, interruptedSubmitCalls)

    val interruptedSubmitTools = tools().copy(submits = HeadlessAct.Submits { _, _ -> throw InterruptedException("submit interrupted") })
    try {
      val submitReport = HeadlessAct.perform(HeadlessMutate.Outcome.SubmitJob(first, reg), interruptedSubmitTools, "job-submit")
      assertEquals(HeadlessRunActivity.EXIT_FAILURE, submitReport.exit)
      assertTrue(Thread.currentThread().isInterrupted)
    } finally {
      Thread.interrupted()
    }
  }

  /** While a submission holds the seed lock, resetting the identity refuses and clears nothing. */
  @Test
  fun resettingRefusesWhileASubmissionIsInFlight() {
    val key = HeadlessTestFixtures.privateKeyHex()
    assertEquals(Secrets.KeyReplacement.REPLACED, secrets.replacePrivateKeyHex(key.value, expected = null))
    val reg = HeadlessTestFixtures.registration()
    storage.saveRegistration(reg)

    val outcome = HeadlessMutate.Outcome.ResetIdentity(clientId = reg.clientId, serverUrl = reg.serverUrl, remoteBenchmarks = 4, unsubmitted = 0)
    withSeedLockHeld {
      val report = perform(outcome, "auth-reset")

      assertEquals(HeadlessRunActivity.EXIT_FAILURE, report.exit)
      assertTrue(report.lines.single(), report.lines.single().startsWith("REFUSED a submission is in flight"))
    }
    assertEquals(reg, storage.loadRegistration())
    assertEquals(key.value, secrets.exportPrivateKeyHex())
  }
}
