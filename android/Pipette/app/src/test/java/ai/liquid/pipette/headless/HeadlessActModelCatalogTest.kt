package ai.liquid.pipette.headless

import ai.liquid.pipette.CellRunStatus
import ai.liquid.pipette.FakeAead
import ai.liquid.pipette.IdentityBundle
import ai.liquid.pipette.LocalStorage
import ai.liquid.pipette.ResultSubmissionOutcome
import ai.liquid.pipette.Secrets
import androidx.test.core.app.ApplicationProvider
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34], application = android.app.Application::class)
class HeadlessActModelCatalogTest {

  private val storage by lazy { LocalStorage(ApplicationProvider.getApplicationContext()) }
  private val secrets by lazy { Secrets(ApplicationProvider.getApplicationContext(), FakeAead()) }

  @org.junit.After
  fun tearDown() {
    ai.liquid.pipette.BenchmarkCatalog.load(ai.liquid.pipette.fakes.InMemoryBenchmarkStore())
  }

  private fun tools() =
    HeadlessAct.Tools(
      storage = storage,
      secrets = secrets,
      runs =
        object : HeadlessAct.Runs {
          override fun resume(jobId: String) = Unit

          override fun retryFailed(jobId: String) = Unit
        },
      pulls = HeadlessAct.Pulls { _, _ -> true },
      externalFilesDir = null,
    )

  @Test
  fun syncRefreshesDeviceModelCatalogWhenRegistered() {
    val regData = HeadlessTestFixtures.registration()
    storage.saveRegistration(regData)
    val manifest = HeadlessTestFixtures.manifest("job-1", cells = listOf(CellRunStatus.COMPLETED))
    var syncedFor: String? = null
    val customTools =
      tools()
        .copy(
          syncsCatalog = HeadlessAct.SyncsCatalog { 4 },
          syncsModelCatalog =
            HeadlessAct.SyncsModelCatalog { reg ->
              syncedFor = reg.clientId
              7
            },
          submits = HeadlessAct.Submits { m, _ -> ResultSubmissionOutcome(m, 1, emptyList()) },
        )

    val report =
      HeadlessAct.perform(
        HeadlessMutate.Outcome.Sync(serverUrl = regData.serverUrl, manifests = listOf(manifest), registration = regData),
        customTools,
        "sync",
      )

    assertEquals(HeadlessRunActivity.EXIT_OK, report.exit)
    assertEquals(regData.clientId, syncedFor)
    assertEquals(listOf("SYNCED server_url=\"${regData.serverUrl}\" benchmarks=4 models=7 submitted=1 errors=0"), report.lines)
  }

  @Test
  fun syncReportsModelCatalogFailureWithoutBlockingSubmissions() {
    val regData = HeadlessTestFixtures.registration()
    storage.saveRegistration(regData)
    val manifest = HeadlessTestFixtures.manifest("job-1", cells = listOf(CellRunStatus.COMPLETED))
    val customTools =
      tools()
        .copy(
          syncsCatalog = HeadlessAct.SyncsCatalog { 4 },
          syncsModelCatalog = HeadlessAct.SyncsModelCatalog { error("descriptor catalog unavailable") },
          submits = HeadlessAct.Submits { m, _ -> ResultSubmissionOutcome(m, 1, emptyList()) },
        )

    val report =
      HeadlessAct.perform(
        HeadlessMutate.Outcome.Sync(serverUrl = regData.serverUrl, manifests = listOf(manifest), registration = regData),
        customTools,
        "sync",
      )

    assertEquals(HeadlessRunActivity.EXIT_OK, report.exit)
    assertEquals(listOf("SYNCED server_url=\"${regData.serverUrl}\" benchmarks=4 models=failed submitted=1 errors=0"), report.lines)
  }

  @Test
  fun syncSkipsModelCatalogWhenCatalogOnly() {
    var modelCatalogCalled = false
    var submitCalled = false
    val reg = HeadlessTestFixtures.registration()
    val customTools =
      tools()
        .copy(
          syncsCatalog = HeadlessAct.SyncsCatalog { 4 },
          syncsModelCatalog =
            HeadlessAct.SyncsModelCatalog {
              modelCatalogCalled = true
              3
            },
          submits =
            HeadlessAct.Submits { m, _ ->
              submitCalled = true
              ai.liquid.pipette.ResultSubmissionOutcome(m, 0, emptyList())
            },
        )

    val report =
      HeadlessAct.perform(
        HeadlessMutate.Outcome.Sync(serverUrl = reg.serverUrl, manifests = emptyList(), registration = reg, catalogOnly = true),
        customTools,
        "sync",
      )

    assertEquals(HeadlessRunActivity.EXIT_OK, report.exit)
    assertFalse(modelCatalogCalled)
    assertFalse(submitCalled)
    assertEquals(listOf("SYNCED server_url=\"${reg.serverUrl}\" benchmarks=4 submitted=0 errors=0"), report.lines)
  }

  @Test
  fun forcedImportClearsOrphanedModelShortListCacheWithoutStoredRegistration() {
    storage.modelListCacheFile.parentFile?.mkdirs()
    storage.modelListCacheFile.writeText("{\"owner\":{},\"body\":\"{}\"}")
    val replaced = HeadlessTestFixtures.privateKeyHex(fill = 99)
    assertEquals(Secrets.KeyReplacement.REPLACED, secrets.replacePrivateKeyHex(replaced.value, expected = null))
    val bundle =
      IdentityBundle(privateKeyHex = HeadlessTestFixtures.privateKeyHex(), registration = HeadlessTestFixtures.registration(), userToken = "hf_user")

    val report = HeadlessAct.perform(HeadlessMutate.Outcome.ImportIdentity(bundle, observedKey = replaced, forced = true), tools(), "auth-import")

    assertEquals(HeadlessRunActivity.EXIT_OK, report.exit)
    assertFalse(storage.modelListCacheFile.exists())
  }
}
