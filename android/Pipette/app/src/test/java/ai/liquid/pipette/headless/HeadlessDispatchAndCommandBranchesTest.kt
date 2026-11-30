package ai.liquid.pipette.headless

import ai.liquid.pipette.CellRunStatus
import ai.liquid.pipette.IdentityBundle
import ai.liquid.pipette.JobManifest
import ai.liquid.pipette.PreauthKey
import ai.liquid.pipette.PrivateKeyHex
import ai.liquid.pipette.RegistrationData
import ai.liquid.pipette.plantypes.DeviceFormFactor
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/** Pure JVM unit tests for additional [HeadlessCommand], [HeadlessMutate], and [HeadlessRunActivity.dispatchNetworkOutcome] branches. */
class HeadlessDispatchAndCommandBranchesTest {

  private fun facts(
    manifests: List<JobManifest> = emptyList(),
    registration: RegistrationData? = null,
    privateKeyHex: PrivateKeyHex? = null,
    privateKeyUnreadable: Boolean = false,
    running: Boolean = false,
  ) =
    HeadlessInspect.Facts(
      buildVersion = "dev-gabc1234-debug",
      packageName = "ai.liquid.pipette.debug",
      registered = registration != null,
      jobRunning = running,
      models = emptyList(),
      manifests = manifests,
      benchmarks = emptyList(),
      selectableIds = emptySet(),
      modelsDirPath = "/sdcard/models",
      freeBytes = 1_000L,
      runtime = HeadlessInspect.Runtime(id = "llama_cpp", available = true, build = "b4567"),
      results = emptyList(),
      registration = registration,
      privateKeyHex = privateKeyHex,
      privateKeyUnreadable = privateKeyUnreadable,
    )

  @Suppress("LongParameterList")
  private fun query(
    verb: HeadlessVerb,
    jobId: String? = null,
    organization: String? = null,
    contactEmail: String? = null,
    clientDetails: String? = null,
    serverUrl: String? = null,
    preauthKey: PreauthKey? = null,
    deviceName: String? = null,
    deviceFormFactor: String? = null,
    unsetDeviceName: Boolean = false,
    force: Boolean = false,
  ) =
    HeadlessCommand.Query(
      verb = verb,
      jobId = jobId,
      organization = organization,
      contactEmail = contactEmail,
      clientDetails = clientDetails,
      serverUrl = serverUrl,
      preauthKey = preauthKey,
      deviceName = deviceName,
      deviceFormFactor = deviceFormFactor,
      unsetDeviceName = unsetDeviceName,
      force = force,
    )

  @Test
  fun parseCoversRegisterBlankNameInvalidFormFactorAndSetDeviceClientDetails() {
    val blankName =
      HeadlessCommand.parse(
        mapOf("verb" to "auth-register", "organization" to "org", "contact_email" to "a@b.c", "client_details" to "d", "device_name" to "  ")
      )
    assertTrue(blankName is HeadlessCommand.Parsed.UsageError)

    val badFactor = HeadlessCommand.parse(mapOf("verb" to "auth-set-device", "device_form_factor" to "fridge"))
    assertTrue(badFactor is HeadlessCommand.Parsed.UsageError)

    val detailsOnly = HeadlessCommand.parse(mapOf("verb" to "auth-set-device", "client_details" to "Pixel 10"))
    assertTrue(detailsOnly is HeadlessCommand.Parsed.Mutate && detailsOnly.query.clientDetails == "Pixel 10")
  }

  @Test
  fun setDeviceCoversUnsetRefusalsAndClientDetailsBranches() {
    assertTrue(HeadlessMutate.resolve(query(HeadlessVerb.AUTH_SET_DEVICE), facts()) is HeadlessMutate.Outcome.Refused)
    assertTrue(HeadlessMutate.resolve(query(HeadlessVerb.AUTH_SET_DEVICE, deviceName = "bad\nname"), facts()) is HeadlessMutate.Outcome.Refused)
    assertTrue(HeadlessMutate.resolve(query(HeadlessVerb.AUTH_SET_DEVICE, deviceFormFactor = "fridge"), facts()) is HeadlessMutate.Outcome.Refused)
    assertTrue(HeadlessMutate.resolve(query(HeadlessVerb.AUTH_SET_DEVICE, clientDetails = "x"), facts()) is HeadlessMutate.Outcome.Refused)
    assertTrue(
      HeadlessMutate.resolve(query(HeadlessVerb.AUTH_SET_DEVICE, deviceName = "Pixel"), facts(running = true)) is HeadlessMutate.Outcome.Refused
    )

    val partial = HeadlessMutate.resolve(query(HeadlessVerb.AUTH_SET_DEVICE, deviceName = "Pixel", clientDetails = "x"), facts())
    assertTrue(partial is HeadlessMutate.Outcome.SetDevice && partial.clientDetails == null && partial.clientDetailsRefusal != null)

    val unset = HeadlessMutate.resolve(query(HeadlessVerb.AUTH_SET_DEVICE, unsetDeviceName = true), facts())
    assertTrue(unset is HeadlessMutate.Outcome.SetDevice && unset.unsetDeviceName)
  }

  @Test
  fun registerCoversOptionalFieldsAndOrphanedKeyRefusal() {
    val regOutcome =
      HeadlessMutate.resolve(
        query(
          HeadlessVerb.AUTH_REGISTER,
          organization = "org",
          contactEmail = "a@b.c",
          clientDetails = "d",
          preauthKey = PreauthKey("pk_1"),
          deviceName = "  Lab Pixel  ",
          deviceFormFactor = "phone",
        ),
        facts(),
      )
    assertEquals(
      HeadlessMutate.Outcome.RegisterIdentity(
        serverUrl = ai.liquid.pipette.AppSettingsStore.DEFAULT_SERVER_URL,
        organization = "org",
        contactEmail = "a@b.c",
        clientDetails = "d",
        preauthKey = PreauthKey("pk_1"),
        deviceName = "Lab Pixel",
        deviceFormFactor = DeviceFormFactor.PHONE,
      ),
      regOutcome,
    )

    val keyOnly = facts(privateKeyHex = HeadlessTestFixtures.privateKeyHex())
    assertTrue(
      HeadlessMutate.resolve(query(HeadlessVerb.AUTH_REGISTER, organization = "org", contactEmail = "a@b.c", clientDetails = "d"), keyOnly)
        is HeadlessMutate.Outcome.Refused
    )
  }

  @Test
  fun unreadableKeyRefusesRegisterResetSubmitAndSync() {
    val reg = HeadlessTestFixtures.registration()
    val manifest = HeadlessTestFixtures.manifest("job-1", cells = listOf(CellRunStatus.COMPLETED))
    val unreadable = facts(manifests = listOf(manifest), registration = reg, privateKeyUnreadable = true)

    assertTrue(
      HeadlessMutate.resolve(query(HeadlessVerb.AUTH_REGISTER, organization = "org", contactEmail = "a@b.c", clientDetails = "d"), unreadable)
        is HeadlessMutate.Outcome.Refused
    )
    assertTrue(HeadlessMutate.resolve(query(HeadlessVerb.AUTH_RESET, force = true), unreadable) is HeadlessMutate.Outcome.Refused)
    assertTrue(HeadlessMutate.resolve(query(HeadlessVerb.JOB_SUBMIT, jobId = "job-1"), unreadable) is HeadlessMutate.Outcome.Refused)
    assertTrue(HeadlessMutate.resolve(query(HeadlessVerb.SYNC), unreadable) is HeadlessMutate.Outcome.Refused)
  }

  @Test
  fun syncCoversKeylessJobFilteringAndRunningRefusal() {
    val m1 = HeadlessTestFixtures.manifest("job-1", cells = listOf(CellRunStatus.COMPLETED))
    val m2 = HeadlessTestFixtures.manifest("job-2", cells = listOf(CellRunStatus.COMPLETED))
    val unreg = facts(manifests = listOf(m1), registration = null)
    assertTrue(
      HeadlessMutate.resolve(query(HeadlessVerb.SYNC, serverUrl = "https://pipette.liquid.ai", jobId = "job-1"), unreg)
        is HeadlessMutate.Outcome.Refused
    )

    val reg = HeadlessTestFixtures.registration()
    val keyless = facts(manifests = listOf(m1), registration = reg, privateKeyHex = null)
    val keylessSync = HeadlessMutate.resolve(query(HeadlessVerb.SYNC), keyless)
    assertEquals(HeadlessMutate.Outcome.Sync(serverUrl = reg.serverUrl, manifests = emptyList(), registration = reg, catalogOnly = true), keylessSync)
    assertTrue(HeadlessMutate.resolve(query(HeadlessVerb.SYNC, jobId = "job-1"), keyless) is HeadlessMutate.Outcome.Refused)

    val ready = facts(manifests = listOf(m1, m2), registration = reg, privateKeyHex = HeadlessTestFixtures.privateKeyHex())
    val filtered = HeadlessMutate.resolve(query(HeadlessVerb.SYNC, jobId = "job-2"), ready)
    assertEquals(HeadlessMutate.Outcome.Sync(serverUrl = reg.serverUrl, manifests = listOf(m2), registration = reg), filtered)
    assertTrue(HeadlessMutate.resolve(query(HeadlessVerb.SYNC, jobId = "missing"), ready) is HeadlessMutate.Outcome.Refused)
    assertTrue(HeadlessMutate.resolve(query(HeadlessVerb.SYNC), ready.copy(jobRunning = true)) is HeadlessMutate.Outcome.Refused)
  }

  @Test
  fun dispatchNetworkOutcomeBalancesHoldsLogsAuthAndRefusesIdentityDrift() {
    val reg = HeadlessTestFixtures.registration()
    val syncQuery = query(HeadlessVerb.SYNC)
    val syncOutcome = HeadlessMutate.Outcome.Sync(reg.serverUrl, emptyList(), reg)
    val holds = mutableListOf<Boolean>()
    val logs = mutableListOf<String>()
    val authLogs = mutableListOf<Pair<HeadlessVerb, List<String>>>()
    val submitting = mutableListOf<Boolean>()
    var inFlightDuringPerform = false

    HeadlessRunActivity.dispatchNetworkOutcome(
      query = syncQuery,
      outcome = syncOutcome,
      hold = { holds += it },
      log = { logs += it },
      logAuth = { v, l -> authLogs += v to l },
      execute = { it() },
      resolveFresh = { syncOutcome },
      perform = {
        inFlightDuringPerform = submitting == listOf(true)
        HeadlessAct.Report(listOf("SYNCED ok"), HeadlessRunActivity.EXIT_OK)
      },
      beginSubmitting = { submitting += true },
      endSubmitting = { submitting += false },
    )
    assertTrue(inFlightDuringPerform)
    assertEquals(listOf(true, false), submitting)
    assertEquals(listOf(true, false), holds)
    assertEquals(listOf("ACCEPTED sync", "SYNCED ok", "BENCH_DONE 0 exit=0"), logs)

    // ImportIdentity with forced=true detects key change between acceptance and executor execution.
    val bundle = IdentityBundle(privateKeyHex = HeadlessTestFixtures.privateKeyHex(), registration = reg, userToken = null)
    val importInitial = HeadlessMutate.Outcome.ImportIdentity(bundle, observedKey = null, forced = true)
    val importDrifted = HeadlessMutate.Outcome.ImportIdentity(bundle, observedKey = HeadlessTestFixtures.privateKeyHex(22), forced = true)
    logs.clear()
    authLogs.clear()
    HeadlessRunActivity.dispatchNetworkOutcome(
      query = query(HeadlessVerb.AUTH_IMPORT),
      outcome = importInitial,
      hold = {},
      log = { logs += it },
      logAuth = { v, l -> authLogs += v to l },
      execute = { it() },
      resolveFresh = { importDrifted },
      perform = { error("must not perform after identity drift") },
    )
    assertTrue(logs.any { it.startsWith("REFUSED auth-import: the identity changed") })
    assertEquals("BENCH_DONE 1 exit=1", logs.last())
    assertEquals(1, authLogs.size)
  }
}
