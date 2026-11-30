package ai.liquid.pipette.headless

import ai.liquid.pipette.BenchmarkCatalog
import ai.liquid.pipette.BenchmarkStore
import ai.liquid.pipette.BenchmarkSync
import ai.liquid.pipette.CompletedResultsCsvExporter
import ai.liquid.pipette.DeviceLabels
import ai.liquid.pipette.FileBenchmarkStore
import ai.liquid.pipette.IdentityWriteLock
import ai.liquid.pipette.JobManifest
import ai.liquid.pipette.LocalSeedSubmitLock
import ai.liquid.pipette.LocalStorage
import ai.liquid.pipette.ManagementClient
import ai.liquid.pipette.ManagementClientException
import ai.liquid.pipette.Model
import ai.liquid.pipette.ModelFile
import ai.liquid.pipette.ModelShortList
import ai.liquid.pipette.RegistrationData
import ai.liquid.pipette.ResultSubmissionOutcome
import ai.liquid.pipette.Secrets
import ai.liquid.pipette.StandardBenchmarks
import ai.liquid.pipette.SubmissionInFlight
import ai.liquid.pipette.plantypes.escapedQuoted
import ai.liquid.pipette.plantypes.escapedText
import java.io.File
import kotlin.concurrent.withLock

/**
 * Carries out what [HeadlessMutate] decided, and returns the lines that say what happened.
 *
 * The fourth part of the split this surface is built on: [HeadlessFacts] gathers, [HeadlessInspect] words an answer, [HeadlessMutate] decides which
 * thing to touch, and this does it. Separated from [HeadlessRunActivity] so the destructive half is reachable from a JVM test, which matters more
 * here than anywhere else on the surface: a delete's failure modes are all quiet, and the only two device passes that exercised these verbs each
 * found something the pure tests could not have.
 *
 * It returns lines rather than logging them, so a test can assert what a caller would have read. The activity logs them and sets its result from
 * [Report.exit].
 */
@Suppress("TooManyFunctions") // one act per mutating verb, plus their report helpers; models-pull's multi-line report pushed it one over
object HeadlessAct {

  /** Where `job-export` writes, beside the model store under `getExternalFilesDir`, so `adb pull` reaches it and uninstall reclaims it. */
  private const val EXPORTS_DIR = "exports"

  /**
   * The two run operations `job-run` maps onto.
   *
   * A narrow interface rather than `JobController` itself, so this object stays constructible in a JVM test and the acts keep no opinion about the
   * controller's other twenty methods. `ModelProvisioner.Downloads` is the same arrangement for the same reason, and the adapter lives at the call
   * site there too.
   *
   * Both members already existed before this verb: `resume` flips CANCELLED cells to PENDING, `retryFailed` flips FAILED ones through `rerunCells`.
   */
  interface Runs {
    fun resume(jobId: String)

    fun retryFailed(jobId: String)
  }

  /**
   * Starts a fetch that outlives this invocation. See [HeadlessPull] for why it cannot happen here.
   *
   * Returns `true` if the fetch was accepted and `false` if this coordinate is already in flight.
   */
  fun interface Pulls {
    fun begin(ref: Model, spelling: String): Boolean
  }

  fun interface Registers {
    fun register(outcome: HeadlessMutate.Outcome.RegisterIdentity): ManagementClient.RegistrationResult
  }

  fun interface Submits {
    fun submit(manifest: JobManifest, registration: RegistrationData): ResultSubmissionOutcome
  }

  fun interface SyncsCatalog {
    fun sync(serverUrl: String): Int
  }

  fun interface SyncsModelCatalog {
    fun sync(registration: RegistrationData): Int?
  }

  fun interface UpdatesClientDetails {
    fun update(serverUrl: String, clientId: String, clientDetails: String): String
  }

  /**
   * What the acts need from the app, in one value.
   *
   * A bundle rather than four parameters on [perform]: the list grew with every verb that needs something new, and a call site passing four
   * positional collaborators is where an argument ends up in the wrong slot. Each field is the narrowest thing that does the job, so a test supplies
   * fakes for the two it exercises and nothing for the rest.
   */
  data class Tools(
    val storage: LocalStorage,
    /** The other half of the device's identity, which only `auth-import` touches. See [perform] for why it travels beside [storage]. */
    val secrets: Secrets,
    val runs: Runs,
    val pulls: Pulls,
    /** `getExternalFilesDir(null)`, nullable in a way that matters: see [exportJob]. */
    val externalFilesDir: File?,
    val benchmarkStore: BenchmarkStore = FileBenchmarkStore(storage.benchmarksDir),
    val registers: Registers = Registers { error("registration collaborator not wired") },
    val submits: Submits = Submits { _, _ -> error("submission collaborator not wired") },
    val syncsCatalog: SyncsCatalog = SyncsCatalog { error("catalog sync collaborator not wired") },
    val syncsModelCatalog: SyncsModelCatalog? = null,
    val updatesClientDetails: UpdatesClientDetails = UpdatesClientDetails { _, _, _ -> error("client details collaborator not wired") },
  )

  /** What happened, in the order it should be logged, and the exit code that goes with it. */
  data class Report(val lines: List<String>, val exit: Int)

  /**
   * Perform [outcome] against the collaborators in [tools].
   *
   * `Tools.secrets` is the other half of the device's identity, and only `auth-import` touches it. It travels beside `Tools.storage` rather than
   * being reached for because the two writes an import makes have to land in one order, and this is the only object that knows the order.
   *
   * `Tools.externalFilesDir` is `getExternalFilesDir(null)`, passed in rather than reached for, because it is the only Android service an act needs
   * and because it is nullable in a way that matters: see [exportJob].
   *
   * The whole body is caught, not just the arms that call [attempt], so a throw from any future arm is still attributed to the verb that caused it.
   * `HeadlessRunActivity.onCreate` catches too and is what guarantees the terminal sentinel; this catch is about the message, which would otherwise
   * be the activity's generic one and would not name the act that failed.
   */
  fun perform(outcome: HeadlessMutate.Outcome, tools: Tools, verb: String): Report =
    runCatching { dispatch(outcome, tools, verb) }
      .onFailure {
        if (it is Error) throw it
        if (it is InterruptedException) Thread.currentThread().interrupt()
      }
      .getOrElse { Report(listOf("FAILED $verb: ${reason(it)}"), HeadlessRunActivity.EXIT_FAILURE) }

  @Suppress("CyclomaticComplexMethod")
  private fun dispatch(outcome: HeadlessMutate.Outcome, tools: Tools, verb: String): Report {
    val storage = tools.storage
    return when (outcome) {
      is HeadlessMutate.Outcome.Refused -> Report(listOf("REFUSED ${outcome.reason}"), HeadlessRunActivity.EXIT_FAILURE)
      is HeadlessMutate.Outcome.DeleteJob ->
        withNoSubmissionInFlight("deleting the job") {
          attempt(verb) {
            val dir = storage.jobDir(outcome.jobId)
            val existed = dir.exists()
            storage.deleteJob(outcome.jobId)
            check(existed) { "no job directory at ${dir.absolutePath}" }
            check(!dir.exists()) { "job directory is still on disk" }
            "DELETED job=${outcome.jobId}"
          }
        }
      is HeadlessMutate.Outcome.DeleteResult ->
        withNoSubmissionInFlight("deleting the result") {
          attempt(verb) {
            storage.clearCellArtifacts(outcome.jobId, outcome.cellId)
            val left =
              listOf(
                  storage.cellPayloadFile(outcome.jobId, outcome.cellId),
                  storage.cellSubmissionFile(outcome.jobId, outcome.cellId),
                  storage.cellMetricsFile(outcome.jobId, outcome.cellId),
                )
                .filter { it.exists() }
            check(left.isEmpty()) {
              val names = left.joinToString(",") { it.name }
              if (left.any { it.name == storage.cellPayloadFile(outcome.jobId, outcome.cellId).name })
                "could not clear $names; the result still lists"
              else "cleared the payload but not $names; the result no longer lists and those bytes remain"
            }
            "DELETED result cell=${outcome.cellId} job=${outcome.jobId}"
          }
        }
      is HeadlessMutate.Outcome.DeleteModels -> deleteModels(storage, outcome.files, verb)
      is HeadlessMutate.Outcome.ExportJob -> exportJob(storage, outcome, verb, tools.externalFilesDir)
      is HeadlessMutate.Outcome.ImportIdentity -> importIdentity(storage, tools.secrets, outcome)
      is HeadlessMutate.Outcome.RerunJob -> rerunJob(tools.runs, outcome, verb)
      is HeadlessMutate.Outcome.PullModel -> {
        var alreadyInFlight = false
        val report =
          attemptLines(verb) {
            if (!tools.pulls.begin(outcome.ref, outcome.spelling)) {
              alreadyInFlight = true
            }
            emptyList()
          }
        if (alreadyInFlight) Report(listOf("FAILED $verb: already fetching '${outcome.spelling}'"), HeadlessRunActivity.EXIT_FAILURE) else report
      }
      is HeadlessMutate.Outcome.ModelPresent ->
        attemptLines(verb) {
          // Answered without touching the provisioner at all: the walk that resolved the coordinate already knows these files and their sizes, and a
          // provisioning script asking "is this device ready" should not pay for a thread to be told yes.
          outcome.files.map { "PRESENT model='${outcome.spelling}' path=${it.path} bytes=${it.sizeBytes}" }
        }
      is HeadlessMutate.Outcome.RegisterIdentity ->
        attempt(verb) {
          // Labels ride with the registration itself: RegistrationService merges them under the identity lock on its own thread, so no
          // reset or import can land between the label write and the identity write, and no monitor is held across the adapter hop.
          val result = tools.registers.register(outcome)
          "REGISTERED client_id=${escapedText(result.clientId, quoted = true)} " +
            "server_url=${escapedText(outcome.serverUrl, quoted = true)} status=${escapedText(result.status, quoted = true)}"
        }
      is HeadlessMutate.Outcome.ResetIdentity -> resetIdentity(storage, tools.secrets, tools.benchmarkStore, outcome, verb)
      is HeadlessMutate.Outcome.SetDevice -> setDevice(storage, tools.updatesClientDetails, outcome, verb)
      is HeadlessMutate.Outcome.SubmitJob -> submitJob(tools.submits, outcome, storage)
      is HeadlessMutate.Outcome.Sync -> sync(tools.syncsCatalog, tools.syncsModelCatalog, tools.submits, tools.benchmarkStore, outcome, storage)
      is HeadlessMutate.Outcome.InitLocalBenchmarks ->
        attempt(verb) {
          // Under the sync lock, like reset: seeding writes store files a background sync must not interleave with.
          val summary =
            LocalSeedSubmitLock.withLock {
              BenchmarkSync.withStoreLockBlocking {
                val seeded = StandardBenchmarks.seedStandardLocal(tools.benchmarkStore)
                BenchmarkCatalog.load(tools.benchmarkStore)
                seeded
              }
            }
          "SEEDED local_benchmarks created=${summary.created} updated=${summary.updated} total=${summary.created + summary.updated}"
        }
    }
  }

  /**
   * Write the restored identity, in the one order that survives an interruption.
   *
   * The signing key goes first, through [Secrets.replacePrivateKeyHex], which stages and promotes under one lock. That call seals the promoted value
   * before it clears anything, which keeps a momentarily unreachable Keystore from destroying every copy of a key at once. It also compares the
   * promoted slot against [HeadlessMutate.Outcome.ImportIdentity.observedKey] first, so an import a concurrent registration overtook writes nothing
   * rather than promoting one identity's key under another's client id. The registration follows, because a registration with no key reports the
   * device as registered while every signed request fails, and an interruption there is the worse of the two half-states. The token goes last,
   * because it is the only part a later `Settings` visit can replace by hand.
   *
   * Each write is checked and a failure throws, which [perform]'s catch turns into `FAILED auth-import: …`. A rerun of the same bundle finishes
   * whatever a failure left half-done: the key it finds is the one this attempt wrote, so [HeadlessMutate] reads it as no conflict and needs no
   * `force=1`.
   *
   * **A forced import never clears the existing Hugging Face token**, even one that replaces another identity. A bundle carrying `user_token`
   * overwrites it; a bundle without one leaves it alone. The token authenticates against huggingface.co rather than against the management server, so
   * it is the operator's to manage and not an attribute of the client id.
   *
   * iOS holds the same position, and it takes reading two files to see it. Its import clears the *per-model* tokens on a replacing import
   * (`AuthCommands.swift`, `replacesAnotherKey ? clearModelTokens() : 0`), and `deleteAllModelHfTokens` filters Keychain accounts on the `hf_token:`
   * prefix (`KeychainHelper.swift`), which the bare `hf_token` account the user token lives in does not match. `deleteHfToken()` is reached only from
   * a user-initiated sign-out in Settings. Even `auth reset force=1` leaves the user token, after a comment weighing whether "forget this device's
   * identity" should take every credential.
   *
   * This client has one token slot rather than one per model, and it is the counterpart of the account iOS preserves. There is nothing here that
   * corresponds to the tokens iOS clears; a bundle's per-model tokens are counted and reported as `model_tokens_discarded=` below.
   *
   * PIP-547 asked for the token to be cleared, from a reading of the model-token clear that does not carry to this slot. The ticket records the
   * correction.
   *
   * The exit code turns on whether a token the bundle carried actually stored, mirroring iOS's `missing == 0`. The identity itself is the half worth
   * having and it is reported as landed either way, but a token that did not store means a gated download 401s later, which is worth an exit code
   * rather than a line the operator has to compare against the export's.
   */
  private fun withNoSubmissionInFlight(action: String, block: () -> Report): Report =
    if (SubmissionInFlight.isActive() || !LocalSeedSubmitLock.tryLock()) {
      Report(listOf("REFUSED a submission is in flight for this device; wait for it to finish before $action"), HeadlessRunActivity.EXIT_FAILURE)
    } else {
      try {
        block()
      } finally {
        LocalSeedSubmitLock.unlock()
      }
    }

  private fun importIdentity(storage: LocalStorage, secrets: Secrets, outcome: HeadlessMutate.Outcome.ImportIdentity): Report =
    withNoSubmissionInFlight("importing an identity") {
      // The whole promotion and save under the identity lock, like registration and reset: a reset landing between the two writes would otherwise
      // leave a registration with no signing key, or a key paired with another client's registration.
      synchronized(IdentityWriteLock) { importIdentityLocked(storage, secrets, outcome) }
    }

  private fun importIdentityLocked(storage: LocalStorage, secrets: Secrets, outcome: HeadlessMutate.Outcome.ImportIdentity): Report {
    val bundle = outcome.bundle
    // The two races read as retryable and the two Keystore faults do not, so each says what the operator should do next rather than sharing one
    // "could not store the signing key" that sends a retry at a fault and a support ticket at a lost race.
    when (secrets.replacePrivateKeyHex(bundle.privateKeyHex.value, outcome.observedKey?.value, overStagedKey = outcome.forced)) {
      Secrets.KeyReplacement.REPLACED -> Unit
      Secrets.KeyReplacement.KEY_CHANGED ->
        error(
          "this device replaced its signing key while the import decided; the import wrote nothing. Rerun it" +
            identities(storage, bundle.registration.clientId)
        )
      Secrets.KeyReplacement.KEY_STAGED ->
        error(
          "a registration is claiming this device; the import wrote nothing. Let it finish and rerun, or pass force=1 if none is running" +
            identities(storage, bundle.registration.clientId)
        )
      Secrets.KeyReplacement.NOT_STAGED -> error("could not stage the signing key; the import wrote nothing")
      Secrets.KeyReplacement.NOT_PROMOTED -> error("could not store the signing key; the import wrote nothing else")
    }
    if (outcome.replacesAnotherKey) {
      // `saveRegistration` only clears when a previous `registration.json` was readable; clear explicitly when replacing another key so an
      // orphaned short-list cache cannot survive a half-cleared install.
      ModelShortList.clear(storage.modelListCacheFile)
    }
    storage.saveRegistration(bundle.registration)
    val restored = if (bundle.userToken?.let { secrets.saveHfToken(it) } == true) 1 else 0
    val missing = bundle.tokenCount - restored
    val line = buildString {
      append("IMPORTED identity client_id=${escapedQuoted(bundle.registration.clientId)} server_url=${escapedQuoted(bundle.registration.serverUrl)}")
      append(" signing_key=ok registration=ok replaced_key=${outcome.replacesAnotherKey} hf_tokens=$restored")
      // Both omitted at zero, on the same grounds as `model`'s absent `repo`: `hf_tokens_failed=0` invites a reader to look for a failure there was
      // none of, and every successful import would carry it.
      if (missing != 0) append(" hf_tokens_failed=$missing")
      // Only an iOS bundle can carry these, and this client has one token slot rather than one per model. Reported because a credential that was
      // silently dropped means a gated download 401s on the restored device with nothing in the log to explain it.
      if (bundle.modelTokenCount != 0) append(" model_tokens_discarded=${bundle.modelTokenCount}")
    }
    return Report(listOf(line), if (missing == 0) HeadlessRunActivity.EXIT_OK else HeadlessRunActivity.EXIT_FAILURE)
  }

  /**
   * The two identities an `auth-import` failure is about, appended to its message.
   *
   * The same pair, in the same spelling, that [HeadlessMutate] appends to a refusal: `pipette-auth` keeps both kinds of declined import, and either
   * one is worth nothing to a later reader if it names no client. `client_id` keeps meaning "this device" as it does everywhere on this surface, so
   * the bundle's takes a key of its own.
   *
   * The device's id is read here rather than carried on the outcome because only these two branches want it, and both have already decided the import
   * writes nothing. Dropped when the device holds no registration, which is the ordinary state for the flow this verb is for.
   */
  private fun identities(storage: LocalStorage, bundleClientId: String): String = buildString {
    storage.loadRegistration()?.clientId?.let { append(" client_id=${escapedQuoted(it)}") }
    append(" bundle_client_id=${escapedQuoted(bundleClientId)}")
  }

  /**
   * Delete each file on its own, then report what actually went.
   *
   * Not one `runCatching` around the loop, which is what this was. [LocalStorage.deleteModel] throws on a path outside the model root, so it can fail
   * on one file while the ones before it are already gone, and a single catch would report total failure for a partial delete. "Failed" that means
   * "some of your models are deleted" is the worst reading available on an unattended surface.
   *
   * Deduplicated by path first. A vision coordinate names its weights and its projector separately and nothing stops a caller writing the same file
   * for both, which `ModelCatalog.resolveCoordinate` faithfully resolves to the same file twice; without this the reclaimed `bytes=` would be double
   * what the disk gave back.
   *
   * Files are named `repo/file` rather than by file name alone. The store buckets by repo, so two repos can hold the same file name, and a bare name
   * would leave a caller unable to tell from the log which one went.
   */
  private fun deleteModels(storage: LocalStorage, files: List<ModelFile>, verb: String): Report {
    // [HeadlessMutate] refuses both empty selections, so this is a latent hole rather than a live one. Stated anyway because the alternative is the
    // one outcome on this surface that prints nothing at all: a caller would read a bare successful sentinel and have no line saying what happened.
    if (files.isEmpty()) return Report(listOf("FAILED $verb: resolved to no files"), HeadlessRunActivity.EXIT_FAILURE)
    val attempted = files.distinctBy { it.path }.map { model -> model to whyNotDeleted(storage, model) }
    val gone = attempted.filter { it.second == null }.map { it.first }
    val deleted =
      if (gone.isEmpty()) emptyList()
      else listOf("DELETED models count=${gone.size} bytes=${gone.sumOf { it.sizeBytes }} files=${gone.joinToString(",", transform = ::label)}")
    val failed = attempted.filter { it.second != null }
    val failure =
      failed
        .takeIf { it.isNotEmpty() }
        ?.let { left ->
          "FAILED $verb: ${left.size} of ${attempted.size} not deleted: " + left.joinToString(", ") { (model, why) -> "${label(model)} ($why)" }
        }
    return Report(deleted + listOfNotNull(failure), if (failed.isEmpty()) HeadlessRunActivity.EXIT_OK else HeadlessRunActivity.EXIT_FAILURE)
  }

  /**
   * Delete one file, and say why it did not go if it did not. Null means it did.
   *
   * Existence is read on both sides of the delete, and the two readings catch different lies. Before, because `deleteModel` no-ops on a file that is
   * not there and returns normally, so a stale entry from `ModelStore`'s cached scan would otherwise be counted as bytes reclaimed when nothing was.
   * After, because `deleteModel` discards `File.delete`'s Boolean, so a file it could not remove also returns normally.
   *
   * The throwable's own message is carried through rather than dropped, since the failure line is the only record a caller on this surface gets, and
   * "outside app model storage" and a permission error want different responses.
   */
  private fun whyNotDeleted(storage: LocalStorage, model: ModelFile): String? {
    val file = File(model.path)
    val existed = file.exists()
    // Handed to the store even when the file is already gone, because `deleteModel` is what invalidates `ModelStore`'s cached scan and this activity
    // can run in a process that holds one. Without the call, the next `verb=models` there would keep listing the file and `storage-status` would keep
    // counting bytes that are not on disk.
    val thrown = runCatching { storage.deleteModel(model) }.onFailure { if (it is Error) throw it }.exceptionOrNull()
    return when {
      !existed -> "already absent"
      // Asked before the throwable, because the delete can succeed and then throw on the way out: `deleteModel` prunes empty parent directories
      // afterwards, and `canonicalPath` in that walk is an IO call. The disk is the authority on whether the bytes went.
      !file.exists() -> null
      thrown != null -> reason(thrown)
      else -> "still on disk after delete"
    }
  }

  /**
   * Write the job's CSV and say where it went.
   *
   * [externalFilesDir] is null while external storage is unmounted, and `File(null, name)` is a path relative to the process working directory rather
   * than an error, so without this the export would land somewhere unreachable and report success.
   */
  private fun exportJob(storage: LocalStorage, outcome: HeadlessMutate.Outcome.ExportJob, verb: String, externalFilesDir: File?): Report =
    attempt(verb) {
      val dir = externalFilesDir ?: error("external storage is unavailable")
      val exportsDir = File(dir, EXPORTS_DIR).apply { mkdirs() }
      val target = File(exportsDir, CompletedResultsCsvExporter.filename(outcome.manifest))
      target.writeText(CompletedResultsCsvExporter.csv(storage, outcome.manifest))
      val payloadsDir = File(exportsDir, outcome.manifest.jobId).apply { mkdirs() }
      outcome.manifest.cells.forEach { cell ->
        val payload = storage.cellPayloadFile(outcome.manifest.jobId, cell.cellId)
        if (payload.exists()) {
          payload.copyTo(File(payloadsDir, "${cell.benchmarkId}_${cell.cellId}.json"), overwrite = true)
        }
      }
      "EXPORTED job=${outcome.manifest.jobId} path=${target.absolutePath} bytes=${target.length()}"
    }

  private fun resetIdentity(
    storage: LocalStorage,
    secrets: Secrets,
    benchmarkStore: BenchmarkStore,
    outcome: HeadlessMutate.Outcome.ResetIdentity,
    verb: String,
  ): Report =
    withNoSubmissionInFlight("resetting the identity") {
      // Under the identity lock with a recheck: the snapshot this outcome carries cannot see a registration that landed while the invocation
      // queued, and deleting that newer identity would destroy a client this invocation never refused over.
      synchronized(IdentityWriteLock) {
        val current = storage.loadRegistration()
        if (current?.clientId != outcome.clientId || (outcome.serverUrl != null && current?.serverUrl != outcome.serverUrl)) {
          Report(listOf("REFUSED $verb: the identity changed after this invocation was accepted"), HeadlessRunActivity.EXIT_FAILURE)
        } else {
          attempt(verb) {
            secrets.deletePrivateKey()
            secrets.deletePendingPrivateKey()
            storage.deleteRegistration()
            storage.deleteDeviceLabels()
            // Under the sync lock: a background sync in flight otherwise recreates the index, details, and sync state after the clear.
            BenchmarkSync.withStoreLockBlocking {
              benchmarkStore.clearRemote()
              BenchmarkCatalog.load(benchmarkStore)
            }
            check(!secrets.hasPrivateKey() && !storage.isRegistered()) { "could not clear the stored identity" }
            "RESET identity client_id=${outcome.clientId?.let { escapedText(it, quoted = true) } ?: "-"} " +
              "server_url=${outcome.serverUrl?.let { escapedText(it, quoted = true) } ?: "-"} " +
              "remote_benchmarks=${outcome.remoteBenchmarks} unsubmitted=${outcome.unsubmitted}"
          }
        }
      }
    }

  private fun saveDeviceLabelsIfNamed(storage: LocalStorage, updated: DeviceLabels, outcome: HeadlessMutate.Outcome.SetDevice) {
    if (outcome.deviceName != null || outcome.deviceFormFactor != null || outcome.unsetDeviceName) {
      storage.saveDeviceLabels(updated)
    }
  }

  @Suppress("ReturnCount") // identity refusal, unreadable labels, the refused leg, and the performed report; each is already its own answer
  private fun setDevice(
    storage: LocalStorage,
    updatesClientDetails: UpdatesClientDetails,
    outcome: HeadlessMutate.Outcome.SetDevice,
    verb: String,
  ): Report {
    // Under the identity lock with a recheck, like reset: a registration replaced while this invocation queued must not receive a PATCH and a
    // label write aimed at the identity the snapshot held.
    synchronized(IdentityWriteLock) {
      val currentRegistration = storage.loadRegistration()
      if (
        currentRegistration?.clientId != outcome.registration?.clientId ||
          (outcome.registration != null && currentRegistration?.serverUrl != outcome.registration.serverUrl)
      ) {
        return Report(listOf("REFUSED $verb: the identity changed after this invocation was accepted"), HeadlessRunActivity.EXIT_FAILURE)
      }
      // Labels are read before any remote mutation: an unreadable label file now fails the act before the PATCH lands, not after it.
      val current =
        try {
          storage.loadDeviceLabels()
        } catch (error: IllegalStateException) {
          return Report(listOf("FAILED $verb: ${reason(error)}"), HeadlessRunActivity.EXIT_FAILURE)
        }
      val updated =
        current.copy(
          deviceName = if (outcome.unsetDeviceName) null else outcome.deviceName ?: current.deviceName,
          deviceFormFactor = outcome.deviceFormFactor ?: current.deviceFormFactor,
        )
      // Both the refused client_details leg and the PATCH leg persist local labels before any remote call, matching the CLI and iOS.
      outcome.clientDetailsRefusal?.let {
        saveDeviceLabelsIfNamed(storage, updated, outcome)
        return Report(listOf("REFUSED $verb: $it"), HeadlessRunActivity.EXIT_FAILURE)
      }
      return attempt(verb) {
        // Labels first, as the CLI and iOS write them: a failed PATCH must not discard a label change the other clients keep.
        saveDeviceLabelsIfNamed(storage, updated, outcome)
        val updatedClientDetails =
          outcome.clientDetails?.let { details ->
            val reg = outcome.registration ?: error("no registration to update client_details")
            updatesClientDetails.update(reg.serverUrl, reg.clientId, details)
          }
        buildString {
          append("UPDATED device")
          updated.deviceName?.let { append(" device_name=${escapedText(it, quoted = true)}") }
          updated.deviceFormFactor?.let { append(" device_form_factor=${it.name.lowercase()}") }
          updatedClientDetails?.let { append(" client_details=${escapedText(it, quoted = true)}") }
        }
      }
    }
  }

  private fun submitJob(submits: Submits, outcome: HeadlessMutate.Outcome.SubmitJob, storage: LocalStorage): Report =
    // Marked in flight before the recheck, so a reset, import, rerun or delete that starts from here on sees this submission; one that
    // finished before the mark is caught by the recheck below instead.
    SubmissionInFlight.mark { submitJobMarked(submits, outcome, storage) }

  private fun submitJobMarked(submits: Submits, outcome: HeadlessMutate.Outcome.SubmitJob, storage: LocalStorage): Report {
    // Rechecked inside the act, like reset and set-device: the snapshot cannot see an identity replaced while this invocation queued.
    val current = storage.loadRegistration()
    if (current?.clientId != outcome.registration.clientId || current?.serverUrl != outcome.registration.serverUrl) {
      return Report(listOf("REFUSED job-submit: the identity changed after this invocation was accepted"), HeadlessRunActivity.EXIT_FAILURE)
    }
    val result = submits.submit(outcome.manifest, outcome.registration)
    val firstError = result.errors.firstOrNull()?.let { " first_error=${escapedText(it, quoted = true)}" }.orEmpty()
    val line = "SUBMITTED job=${outcome.manifest.jobId} submitted=${result.submitted} errors=${result.errors.size}$firstError"
    return Report(listOf(line), if (result.errors.isEmpty()) HeadlessRunActivity.EXIT_OK else HeadlessRunActivity.EXIT_FAILURE)
  }

  private fun sync(
    syncsCatalog: SyncsCatalog,
    syncsModelCatalog: SyncsModelCatalog?,
    submits: Submits,
    benchmarkStore: BenchmarkStore,
    outcome: HeadlessMutate.Outcome.Sync,
    storage: LocalStorage,
  ): Report {
    // Marked for the whole invocation when it will submit, catalog phase included: the submission half is what destructive acts must see,
    // and it is decided by the outcome, not by when the catalog pull finishes.
    if (outcome.registration == null || outcome.catalogOnly) {
      return performSync(syncsCatalog, syncsModelCatalog, submits, benchmarkStore, outcome, storage)
    }
    return SubmissionInFlight.mark { performSync(syncsCatalog, syncsModelCatalog, submits, benchmarkStore, outcome, storage) }
  }

  @Suppress("LongParameterList")
  private fun performSync(
    syncsCatalog: SyncsCatalog,
    syncsModelCatalog: SyncsModelCatalog?,
    submits: Submits,
    benchmarkStore: BenchmarkStore,
    outcome: HeadlessMutate.Outcome.Sync,
    storage: LocalStorage,
  ): Report {
    // Each step contained on its own: the catalog pull, the device model short list, and the submissions are independent, so a list outage must not
    // block payloads the batch endpoint may still accept, and the report must say which half failed.
    val catalog =
      runCatching {
          val count = syncsCatalog.sync(outcome.serverUrl)
          BenchmarkSync.withStoreLockBlocking { BenchmarkCatalog.load(benchmarkStore) }
          count
        }
        .onFailure {
          if (it is Error) throw it
          if (it is InterruptedException) Thread.currentThread().interrupt()
        }
    var modelsPart = ""
    var submitted = 0
    var errors = 0
    var firstError = catalog.exceptionOrNull()?.let { reason(it) }
    val registration = outcome.registration
    if (registration != null && !outcome.catalogOnly && !Thread.currentThread().isInterrupted) {
      modelsPart = syncModelsPart(syncsModelCatalog, registration, storage)
      if (!Thread.currentThread().isInterrupted) {
        val counts = submitAll(submits, outcome.manifests, registration, storage, firstError)
        submitted += counts.first
        errors += counts.second
        if (firstError == null) firstError = counts.third
      }
    }
    val benchmarksPart = catalog.fold(onSuccess = { "benchmarks=$it" }, onFailure = { "benchmarks=failed" })
    val failurePart = firstError?.let { " first_error=${escapedText(it, quoted = true)}" }.orEmpty()
    val line =
      "SYNCED server_url=${escapedText(outcome.serverUrl, quoted = true)} $benchmarksPart$modelsPart submitted=$submitted errors=$errors$failurePart"
    val exit = if (catalog.isSuccess && errors == 0) HeadlessRunActivity.EXIT_OK else HeadlessRunActivity.EXIT_FAILURE
    return Report(listOf(line), exit)
  }

  private fun rerunJob(runs: Runs, outcome: HeadlessMutate.Outcome.RerunJob, verb: String): Report =
    withNoSubmissionInFlight("rerunning the job") {
      attempt(verb) {
        when (outcome.scope) {
          HeadlessMutate.RunScope.CANCELLED -> runs.resume(outcome.jobId)
          HeadlessMutate.RunScope.FAILED -> runs.retryFailed(outcome.jobId)
        }
        "STARTED job=${outcome.jobId} scope=${outcome.scope.spelling} cells=${outcome.cellIds.size}"
      }
    }

  /** Submitted and error counts plus the first error seen, submitting per manifest so one throw discards nothing after it. */
  private fun submitAll(
    submits: Submits,
    manifests: List<JobManifest>,
    registration: RegistrationData,
    storage: LocalStorage,
    initialError: String?,
  ): Triple<Int, Int, String?> {
    var submitted = 0
    var errors = 0
    var firstError = initialError
    for (manifest in manifests) {
      // Rechecked per manifest inside the act: an identity replaced mid-sync stops the submissions instead of signing under it. The
      // report still carries what already landed, so a partial sync is visible rather than reading as nothing done.
      val current = storage.loadRegistration()
      val identityChanged = current?.clientId != registration.clientId || current?.serverUrl != registration.serverUrl
      if (identityChanged) {
        errors += 1
        if (firstError == null) firstError = "the identity changed after this invocation was accepted"
      } else {
        runCatching { submits.submit(manifest, registration) }
          .onSuccess { result ->
            submitted += result.submitted
            errors += result.errors.size
            if (firstError == null) firstError = result.errors.firstOrNull()
          }
          .onFailure {
            if (it is Error) throw it
            if (it is InterruptedException) Thread.currentThread().interrupt()
            errors += 1
            if (firstError == null) firstError = reason(it)
          }
      }
      if (identityChanged || Thread.currentThread().isInterrupted) break
    }
    return Triple(submitted, errors, firstError)
  }

  /**
   * Run one act that produces a single line, reporting a throw as a failure.
   *
   * Where an act that succeeds gets its line, and the exit code that goes with it. Every act here touches the filesystem, where a permission or a
   * race is always reachable, so the failure arm is the normal path rather than a formality.
   */
  private inline fun attempt(verb: String, act: () -> String): Report = attemptLines(verb) { listOf(act()) }

  /** [attempt] for an act whose report is more than one line, which today is a vision `models-pull`: one line per file it ensured. */
  private inline fun attemptLines(verb: String, act: () -> List<String>): Report =
    runCatching(act)
      .onFailure {
        if (it is Error) throw it
        if (it is InterruptedException) Thread.currentThread().interrupt()
      }
      .fold(
        onSuccess = { Report(it, HeadlessRunActivity.EXIT_OK) },
        onFailure = { Report(listOf("FAILED $verb: ${reason(it)}"), HeadlessRunActivity.EXIT_FAILURE) },
      )

  /**
   * A throwable as one log-safe line. A management failure names its status only, since the body is server controlled text; anything else is escaped
   * through `escapedText` so controls and non-ASCII cannot forge a record, without quoting or cutting the message: several of these messages carry an
   * identity suffix the audit stream exists to keep, and a cap would cut exactly that tail.
   */
  internal fun reason(error: Throwable): String =
    when (error) {
      is ManagementClientException -> "management server returned HTTP ${error.statusCode}"
      else -> escapedText(error.message ?: error.javaClass.simpleName)
    }

  private fun label(model: ModelFile): String = model.hfRepo?.let { "$it/${model.name}" } ?: model.name
}

private fun syncModelsPart(syncsModelCatalog: HeadlessAct.SyncsModelCatalog?, registration: RegistrationData, storage: LocalStorage): String {
  val current = if (syncsModelCatalog == null) null else storage.loadRegistration()
  if (syncsModelCatalog == null || current?.clientId != registration.clientId || current.serverUrl != registration.serverUrl) return ""
  return runCatching { syncsModelCatalog.sync(registration) }
    .onFailure {
      if (it is Error) throw it
      if (it is InterruptedException) Thread.currentThread().interrupt()
    }
    .fold(onSuccess = { count -> count?.let { " models=$it" }.orEmpty() }, onFailure = { " models=failed" })
}
