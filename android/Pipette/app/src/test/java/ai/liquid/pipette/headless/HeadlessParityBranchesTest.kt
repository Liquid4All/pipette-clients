package ai.liquid.pipette.headless

import ai.liquid.pipette.BenchmarkCatalog
import ai.liquid.pipette.CellRunStatus
import ai.liquid.pipette.DeviceLabels
import ai.liquid.pipette.FakeAead
import ai.liquid.pipette.LocalStorage
import ai.liquid.pipette.ModelUri
import ai.liquid.pipette.ResultSubmissionOutcome
import ai.liquid.pipette.Secrets
import ai.liquid.pipette.fakes.InMemoryBenchmarkStore
import ai.liquid.pipette.plantypes.DeviceFormFactor
import androidx.test.core.app.ApplicationProvider
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

/** Covers additional Robolectric-backed execution branches in [HeadlessAct]. */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34], application = android.app.Application::class)
class HeadlessParityBranchesTest {
  private val storage by lazy { LocalStorage(ApplicationProvider.getApplicationContext()) }
  private val secrets by lazy { Secrets(ApplicationProvider.getApplicationContext(), FakeAead()) }

  @After
  fun tearDown() {
    BenchmarkCatalog.load(InMemoryBenchmarkStore())
  }

  private fun tools(updatesClientDetails: HeadlessAct.UpdatesClientDetails = HeadlessAct.UpdatesClientDetails { _, _, d -> d }) =
    HeadlessTestFixtures.tools(storage, secrets, updatesClientDetails)

  @Test
  fun setDeviceUnsetsDeviceNameAndUpdatesClientDetails() {
    val regData = HeadlessTestFixtures.registration()
    storage.saveRegistration(regData)
    storage.saveDeviceLabels(DeviceLabels(deviceName = "Old Name", deviceFormFactor = DeviceFormFactor.PHONE))
    var patchedWith: String? = null
    val customTools =
      tools(
        updatesClientDetails =
          HeadlessAct.UpdatesClientDetails { _, _, details ->
            patchedWith = details
            details
          }
      )

    val report =
      HeadlessAct.perform(
        HeadlessMutate.Outcome.SetDevice(
          deviceName = null,
          deviceFormFactor = null,
          clientDetails = "new details",
          registration = regData,
          unsetDeviceName = true,
        ),
        customTools,
        "auth-set-device",
      )

    assertEquals(HeadlessRunActivity.EXIT_OK, report.exit)
    assertEquals("new details", patchedWith)
    assertEquals(null, storage.loadDeviceLabels().deviceName)
    assertEquals(DeviceFormFactor.PHONE, storage.loadDeviceLabels().deviceFormFactor)
    assertTrue(report.lines.single().contains("client_details=\"new details\""))
  }

  @Test
  fun submitJobReportsErrorsAndRefusesIdentityDrift() {
    val regData = HeadlessTestFixtures.registration()
    storage.saveRegistration(regData)
    val manifest = HeadlessTestFixtures.manifest("job-submit-err", cells = listOf(CellRunStatus.COMPLETED))
    val errTools = tools().copy(submits = HeadlessAct.Submits { m, _ -> ResultSubmissionOutcome(m, 0, listOf("http 500")) })

    val errReport = HeadlessAct.perform(HeadlessMutate.Outcome.SubmitJob(manifest, regData), errTools, "job-submit")
    assertEquals(HeadlessRunActivity.EXIT_FAILURE, errReport.exit)
    assertEquals(listOf("SUBMITTED job=job-submit-err submitted=0 errors=1 first_error=\"http 500\""), errReport.lines)

    storage.saveRegistration(regData.copy(clientId = "ev1_other"))
    val driftReport = HeadlessAct.perform(HeadlessMutate.Outcome.SubmitJob(manifest, regData), errTools, "job-submit")
    assertEquals(HeadlessRunActivity.EXIT_FAILURE, driftReport.exit)
    assertTrue(driftReport.lines.single().startsWith("REFUSED job-submit:"))
  }

  @Test
  fun syncReportsSubmissionErrorsAndRefusesMidSyncIdentityDrift() {
    val regData = HeadlessTestFixtures.registration()
    storage.saveRegistration(regData)
    val manifest = HeadlessTestFixtures.manifest("job-sync-err", cells = listOf(CellRunStatus.COMPLETED))
    val errTools =
      tools()
        .copy(
          syncsCatalog = HeadlessAct.SyncsCatalog { 2 },
          submits = HeadlessAct.Submits { m, _ -> ResultSubmissionOutcome(m, 0, listOf("batch rejected")) },
        )

    val errReport = HeadlessAct.perform(HeadlessMutate.Outcome.Sync(regData.serverUrl, listOf(manifest), regData), errTools, "sync")
    assertEquals(HeadlessRunActivity.EXIT_FAILURE, errReport.exit)
    assertTrue(errReport.lines.single().contains("errors=1 first_error=\"batch rejected\""))

    val driftTools =
      tools()
        .copy(
          syncsCatalog =
            HeadlessAct.SyncsCatalog {
              storage.saveRegistration(regData.copy(clientId = "ev1_drifted"))
              2
            }
        )
    val driftReport = HeadlessAct.perform(HeadlessMutate.Outcome.Sync(regData.serverUrl, listOf(manifest), regData), driftTools, "sync")
    assertEquals(HeadlessRunActivity.EXIT_FAILURE, driftReport.exit)
    assertTrue(driftReport.lines.single().contains("identity changed"))
  }

  @Test
  fun pullModelRefusesDuplicateInFlightFetch() {
    val customTools = tools().copy(pulls = HeadlessAct.Pulls { _, _ -> false })
    val coordinate = "gguf-text://repo=org/model&path=model.gguf"
    val ref = (ModelUri.parse(coordinate) as ModelUri.Result.Ok).model
    val report = HeadlessAct.perform(HeadlessMutate.Outcome.PullModel(ref, coordinate), customTools, "models-pull")
    assertEquals(HeadlessRunActivity.EXIT_FAILURE, report.exit)
    assertEquals(listOf("FAILED models-pull: already fetching '$coordinate'"), report.lines)
  }
}
