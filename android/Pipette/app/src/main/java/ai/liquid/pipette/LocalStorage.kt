package ai.liquid.pipette

import ai.liquid.pipette.plantypes.BenchmarkDefinition
import ai.liquid.pipette.plantypes.BenchmarkParams
import ai.liquid.pipette.plantypes.BenchmarkType
import ai.liquid.pipette.plantypes.DeviceInfo as PlanDeviceInfo
import ai.liquid.pipette.plantypes.PlanJson
import android.content.Context
import android.net.Uri
import java.io.File
import java.io.FileOutputStream
import kotlinx.serialization.json.jsonObject
import org.json.JSONObject

class LocalStorage(private val context: Context) : JobStore {
  private val root: File = File(context.filesDir, "Pipette").apply { mkdirs() }
  private val metadataDir: File = File(root, "metadata").apply { mkdirs() }
  val jobsDir: File = File(root, "jobs").apply { mkdirs() }
  /** Home for the server-synced benchmark catalog (`state/index.json`, `state/sync.json`, `detail/`). See [FileBenchmarkStore]. */
  val benchmarksDir: File = File(root, "benchmarks").apply { mkdirs() }
  private val legacyModelsDir: File = File(root, "models")
  val modelsDir: File = File(context.getExternalFilesDir(null) ?: root, "models").apply { mkdirs() }
  private val modelStore = ModelStore(modelsDir)

  private val registrationFile: File = File(metadataDir, "registration.json")
  private val deviceLabelsFile: File = File(metadataDir, "device_labels.json")

  /** The last catalog short list and the registration that fetched it. See [ModelShortList]. */
  val modelListCacheFile: File = File(root, "catalog/short-list.json")

  init {
    migrateLegacyModelsDir()
    modelStore.availableModels()
  }

  fun isRegistered(): Boolean = loadRegistration() != null

  /** Save [data]. A registration for another identity clears the model list, which can hold the previous organization's private entries. */
  fun saveRegistration(data: RegistrationData) {
    val previous = loadRegistration()
    writeJson(registrationFile, data.toJson())
    if (previous != null && ModelShortList.Owner.of(previous) != ModelShortList.Owner.of(data)) ModelShortList.clear(modelListCacheFile)
  }

  override fun loadRegistration(): RegistrationData? = readJson(registrationFile)?.let { runCatching { RegistrationData.fromJson(it) }.getOrNull() }

  fun deleteRegistration() {
    registrationFile.delete()
    ModelShortList.clear(modelListCacheFile)
  }

  fun loadDeviceLabels(): DeviceLabels {
    val json = readJson(deviceLabelsFile)
    if (json == null && deviceLabelsFile.exists()) {
      // A present but unreadable label file must not read as empty: merge writers would rewrite it holding only the field they named.
      error("the stored device labels cannot be read")
    }
    return json?.let { DeviceLabels.fromJson(it) } ?: DeviceLabels()
  }

  fun saveDeviceLabels(labels: DeviceLabels) {
    writeJson(deviceLabelsFile, labels.toJson())
  }

  fun deleteDeviceLabels() {
    deviceLabelsFile.delete()
  }

  fun recoverInterruptedJobs() {
    loadAllJobManifests().forEach { manifest -> if (manifest.recoverInterruptedRunState()) saveJobManifest(manifest) }
  }

  override fun saveJobManifest(manifest: JobManifest) {
    val dir = jobDir(manifest.jobId).apply { mkdirs() }
    File(dir, "cells").mkdirs()
    writeJson(File(dir, "manifest.json"), manifest.toJson())
  }

  override fun loadJobManifest(jobId: String): JobManifest? =
    readJson(File(jobDir(jobId), "manifest.json"))?.let { runCatching { JobManifest.fromJson(it) }.getOrNull() }

  fun loadAllJobManifests(): List<JobManifest> =
    jobsDir
      .listFiles { file -> file.isDirectory }
      ?.mapNotNull { dir -> readJson(File(dir, "manifest.json")) }
      ?.mapNotNull { json -> runCatching { JobManifest.fromJson(json) }.getOrNull() }
      ?.sortedByDescending { it.createdAt } ?: emptyList()

  fun deleteJob(jobId: String) {
    jobDir(jobId).deleteRecursively()
  }

  fun resetDeviceData() {
    jobsDir.deleteRecursively()
    modelsDir.deleteRecursively()
    legacyModelsDir.deleteRecursively()
    modelStore.clear()
    jobsDir.mkdirs()
    modelsDir.mkdirs()
  }

  /**
   * Cells in [manifest] whose completed result is still on disk and has never been uploaded.
   *
   * One definition, because two screens quote this number at the user and they must not disagree: the job detail's "Submit N Results" button reads
   * this, and the Settings sign-out warning reads [unsubmittedResultCountOnDevice] over the whole store.
   */
  fun unsubmittedResultCount(manifest: JobManifest): Int = manifest.cells.count { isUnsubmitted(manifest.jobId, it) }

  /** [unsubmittedResultCount] without locally seeded cells, which are never uploaded and so never block anything on their account. */
  fun unsubmittedResultCount(manifest: JobManifest, excludingBenchmarkIds: Set<String>): Int =
    manifest.cells.count { it.benchmarkId !in excludingBenchmarkIds && isUnsubmitted(manifest.jobId, it) }

  /**
   * Whether this one cell's result is on disk and has never been acked. The single spelling of the three clauses, shared with
   * [unsubmittedResultCount] and with the per-cell "Submit" affordances, which add their own registration check on top. The iOS twin is
   * `ResultsStore.isUnsubmitted`.
   */
  fun isUnsubmitted(jobId: String, cell: JobCell): Boolean =
    cell.runStatus == CellRunStatus.COMPLETED && cell.serverJobId.isNullOrBlank() && submittablePayloadDir(jobId, cell.cellId) != null

  /**
   * Device-wide total of [unsubmittedResultCount]. Named apart from it rather than overloading, because by default this one reads the job store
   * instead of a manifest it was handed: it parses every manifest on disk and stats a payload per completed cell, so keep it off the main thread.
   *
   * The nearest iOS call is `ResultsStore.deletableResultCount(across:)`, which takes the manifests already in hand. It is not on this branch yet: it
   * arrives with #1196, which this stack sits under and has not been restacked onto, where it still reads `unsubmittedResultCount(across:)`. Not a
   * twin either way: that change split "what can still be uploaded" from "what a reset would destroy" and pointed the sign-out warning at the second,
   * while this counts the first for both. Worth settling which predicate the warning should quote on each platform, since they are answering the same
   * question for the user.
   *
   * [manifests] is for a caller that has already paid for the walk and would otherwise repeat it, which is the only reason it is a parameter.
   */
  fun unsubmittedResultCountOnDevice(manifests: List<JobManifest> = loadAllJobManifests()): Int = manifests.sumOf { unsubmittedResultCount(it) }

  /** Device-wide total without locally seeded cells, for the reset decision that sync can never drain. */
  fun unsubmittedResultCountOnDevice(manifests: List<JobManifest>, excludingBenchmarkIds: Set<String>): Int =
    manifests.sumOf { unsubmittedResultCount(it, excludingBenchmarkIds) }

  fun jobDir(jobId: String): File = File(jobsDir, jobId)

  fun cellArtifactsDir(jobId: String, cellId: String): File = File(File(jobDir(jobId), "cells"), cellId)

  fun ensureCellArtifactsDir(jobId: String, cellId: String): File = cellArtifactsDir(jobId, cellId).apply { mkdirs() }

  fun cellPayloadFile(jobId: String, cellId: String): File = File(cellArtifactsDir(jobId, cellId), "payload.json")

  fun cellMetricsFile(jobId: String, cellId: String): File = File(cellArtifactsDir(jobId, cellId), "metrics.json")

  fun cellSubmissionFile(jobId: String, cellId: String): File = File(cellArtifactsDir(jobId, cellId), "submission.json")

  fun submittablePayloadDir(jobId: String, cellId: String): File? {
    val dir = cellArtifactsDir(jobId, cellId)
    return if (File(dir, "payload.json").exists()) dir else null
  }

  fun saveSubmission(record: CellSubmissionRecord, jobId: String, cellId: String) {
    writeJson(cellSubmissionFile(jobId, cellId).also { it.parentFile?.mkdirs() }, record.toJson())
  }

  fun loadSubmission(jobId: String, cellId: String): CellSubmissionRecord? =
    readJson(cellSubmissionFile(jobId, cellId))?.let { runCatching { CellSubmissionRecord.fromJson(it) }.getOrNull() }

  override fun clearCellArtifacts(jobId: String, cellId: String) {
    cellPayloadFile(jobId, cellId).delete()
    cellSubmissionFile(jobId, cellId).delete()
    cellMetricsFile(jobId, cellId).delete()
  }

  fun modelDestFile(repo: String?, filename: String): File {
    val dest = File(modelsDir, modelRelativePath(repo, filename))
    dest.parentFile?.mkdirs()
    return dest
  }

  override fun resolveModelPath(storedPath: String?): String? {
    if (storedPath == null) return null
    // A 0-byte file is a truncated write, not a present model: absent here is what routes the caller to provisioning, which refetches it.
    val stored = File(storedPath)
    if (stored.isFile && stored.length() > 0L) {
      val rootCanonical = modelsDir.canonicalPath
      val path = stored.canonicalPath
      if (path == rootCanonical || path.startsWith(rootCanonical + File.separator)) return storedPath
    }
    return resolveModelPath(storedPath, modelsDir)
  }

  override fun resolveModelFile(storageKey: String): String? = resolveModelFile(storageKey, modelsDir)

  fun availableModels(): List<ModelFile> = modelStore.availableModels()

  fun copyModelFromUri(uri: Uri, fallbackName: String, repo: String? = null): ModelFile {
    val name = fallbackName.ifBlank { "model-${System.currentTimeMillis()}.gguf" }
    val dest = modelDestFile(repo, name)
    context.contentResolver.openInputStream(uri).use { input ->
      requireNotNull(input) { "Unable to open selected file" }
      FileOutputStream(dest).use { output -> input.copyTo(output) }
    }
    return registerModelFile(dest, repo)
  }

  fun registerModelFile(file: File, repo: String?, displayName: String? = null, modelId: String? = null): ModelFile {
    require(file.exists()) { "Model file does not exist: ${file.absolutePath}" }
    return modelStore.registerModel(file, repo, displayName, modelId)
  }

  /**
   * Delete a download artifact (e.g. a cancelled `.part`) and prune any now-empty repo directories up to the models root, so cancel leaves nothing
   * behind.
   */
  fun deleteDownloadArtifact(file: File) {
    if (file.exists()) file.delete()
    pruneEmptyModelParents(file.parentFile)
  }

  fun deleteModel(model: ModelFile) {
    val file = File(model.path)
    val rootPath = modelsDir.canonicalPath
    val filePath = file.canonicalPath
    require(filePath == rootPath || filePath.startsWith("$rootPath${File.separator}")) { "Model file is outside app model storage" }
    if (file.exists()) file.delete()
    // Invalidated before the prune, not after it. The prune walks parents and calls `canonicalPath`, which is IO and can throw; with the order
    // reversed, a throw there would leave [modelStore] still listing a file that is gone, so every later read of the cache in this process would
    // count bytes the disk no longer holds. Tidying empty directories is the lesser job of the two and should not be able to skip the greater one.
    modelStore.invalidate()
    pruneEmptyModelParents(file.parentFile)
  }

  /**
   * `model_descriptor`: the lossless coordinate the server stores opaquely. Elided rather than emitted as a placeholder for a source-less cell (an
   * imported file with no HF slug, or a filename that is not a valid `*.gguf`), which the server would reject as an invalid descriptor. Android does
   * not apply `model_flags` during execution, so the payload carries only `model_descriptor`.
   */
  private fun putModelDescriptor(json: JSONObject, model: Model?) {
    if (model == null) return
    json.put("model_descriptor", SubmissionRef.model(model))
  }

  /**
   * `benchmark_type` + `benchmark_params`: what the client ran, which the server checks against its catalog. The crate's declared `benchmark_params`,
   * untagged, with its tag lifted into the body's own `benchmark_type`. Both or neither, as the crate's `declared_benchmark_params` writes them; a
   * pair that disagrees with mgmt's catalog is refused, so a stale cached definition is no longer filed under its id.
   */
  private fun putDeclaredBenchmark(json: JSONObject, benchmark: BenchmarkDefinition?) {
    val params = benchmark?.let(BenchmarkParams::from) ?: return
    json.put("benchmark_type", params.benchmarkType.wire)
    json.put("benchmark_params", PlanJson.encodeToJsonElement(BenchmarkParams.Serializer, params).toOrgJson())
  }

  /**
   * The crate's flattened `DeviceInfo`, from the mirror's, in its field order: name, form factor, OS name / version / build / security patch (the
   * last two omitted, not null, when the platform reports nothing), chip, RAM. The GPU/NPU fields are omitted (not null) when absent, which on
   * Android is always.
   */
  private fun putDeviceIdentity(json: JSONObject) {
    // Labels are auxiliary here: an unreadable label file must not destroy a completed measurement, so the payload is written without them.
    val labels = runCatchingNonError { loadDeviceLabels() }.getOrDefault(DeviceLabels())
    PlanJson.encodeToJsonElement(PlanDeviceInfo.serializer(), deviceIdentity(context, labels)).jsonObject.forEach { (key, value) ->
      json.put(key, value.toOrgJson())
    }
  }

  override fun writePayload(
    resultJson: String,
    cellId: String,
    jobId: String,
    modelName: String,
    modelPath: String,
    mmprojPath: String?,
    modelRef: Model?,
    runtimeFlags: RuntimeFlagRef,
    runtimeVersion: String,
    runtimeCpuBackend: String?,
    benchmarkType: BenchmarkType,
    readinessPolicy: ReadinessPolicy,
    benchmarkCpuAffinity: CpuAffinitySnapshot?,
    benchmark: BenchmarkDefinition?,
  ) {
    val json = JSONObject(resultJson)
    val modelFile = File(modelPath)
    val mmprojFilename = mmprojPath?.let { File(it).name }
    // Older manifests need to recover their declared coordinate from the repo slug and filenames; newer ones carry [modelRef] with any revision pin.
    val model = modelRef ?: SubmissionRef.typedModelOrNull(modelName, modelFile.name, mmprojFilename)
    putDeclaredBenchmark(json, benchmark)
    json.put("model_name", modelName)
    json.put("model_quant", parseQuant(modelFile.name) ?: "unknown")
    // model_descriptor / runtime_descriptor: the lossless typed descriptors the server stores opaquely (mmproj_quant was retired server-side).
    // model_descriptor is elided for a source-less cell (imported file with no HF slug); Android does not apply model flags during execution, so the
    // payload carries only model_descriptor.
    putModelDescriptor(json, model)
    json.put("submitted_at", DateFormats.isoNow())
    // This app build: the harness, not the engine it drove (runtime_version).
    // The server stores it opaquely as a grouping key, so a shift in the numbers
    // can be attributed to an app change rather than to the device.
    //
    // BUILD_VERSION, not VERSION_NAME: this is the version the APK was PUBLISHED
    // as (build.yml's `release-metadata`, e.g. "2026.08.11-640d96e8"), which is
    // also the GitHub release's tag, so a row maps to a downloadable artifact by
    // equality. VERSION_NAME is the user-visible app version and is constrained
    // by what Play accepts; it cannot also be this. "dev" on a local build,
    // "<version>-debug" on a debug build. See app/build.gradle.kts.
    json.put("client_version", BuildConfig.BUILD_VERSION)
    json.put("runtime_name", "llamacpp_apk_pipette")
    json.put("runtime_version", runtimeVersion)
    json.put("runtime_descriptor", SubmissionRef.runtime(runtimeVersion))
    json.put("runtime_flags", SubmissionRef.runtimeFlags(runtimeFlags))
    // What the harness ran under, next to the engine's load knobs above: the
    // readiness policy this cell was gated by. Omitted (not null) for a cell the
    // flag schema reports no readiness for. See SubmissionRef.benchmarkFlagsOrNull.
    SubmissionRef.benchmarkFlagsOrNull(benchmarkType, readinessPolicy)?.let { json.put("benchmark_flags", it) }
    // Active CPU backend variant the loader selected for this device (the
    // ggml feature descriptor, e.g. "dotprod,fp16_va,neon"); omitted when
    // not yet known. Lets result analysis detect a backend change.
    runtimeCpuBackend?.let { json.put("runtime_cpu_variant", it) }
    putDeviceIdentity(json)
    // Run-environment power state (captured at completion ≈ during the run),
    // recorded locally (CSV export) and on the submission. Optional fields
    // are omitted (not null) when the platform won't report them.
    DeviceInfo.batteryLevel(context)?.let { json.put("device_battery_level", it) }
    DeviceInfo.powerState(context)?.let { json.put("device_power_state", it) }
    json.put("device_power_save_mode", DeviceInfo.isPowerSaveMode(context))
    // Diagnostic: the cpuset group + CPU affinity the :benchmark process ran
    // under, to surface OEM demotion (e.g. Samsung throttling a non-top-app
    // service process off the prime cores). Omitted when unreadable / the
    // service wasn't bound. These keys ride the submission payload but pipette-
    // mgmt has no typed field for them yet, so the server currently drops them
    // on ingest. The CSV export is the only consumer until mgmt adds them (see
    // PIP follow-up). Forward-compatible: harmless once the server fields land.
    benchmarkCpuAffinity?.let { affinity ->
      affinity.cpusetPath?.let { json.put("device_android_cpuset", it) }
      affinity.allowedCpus?.let { json.put("device_android_cpu_affinity_list", it) }
      json.put("device_android_cpu_affinity_excludes_top_tier", affinity.excludesTopTier)
    }
    // Wire shape mirrors pipette-ops `BenchmarkSubmissionPayload` /
    // `DeviceInfo`: optional GPU/NPU fields are omitted (not null) when
    // absent, and no `job_id` is sent (the server assigns it on submit). The
    // projector coordinate now rides inside `model_descriptor` (VL variant), so
    // the standalone `mmproj_quant` field is no longer emitted.

    val dir = ensureCellArtifactsDir(jobId, cellId)
    writeJson(File(dir, "payload.json"), json)
    cellSubmissionFile(jobId, cellId).delete()
    cellMetricsFile(jobId, cellId).delete()
  }

  private fun migrateLegacyModelsDir() {
    if (!legacyModelsDir.exists()) return
    if (legacyModelsDir.canonicalPath == modelsDir.canonicalPath) return
    val files = legacyModelsDir.walkTopDown().filter { it.isFile && it.extension.equals("gguf", ignoreCase = true) }.toList()
    files.forEach { file ->
      val relative = file.relativeTo(legacyModelsDir).invariantSeparatorsPath
      val dest = File(modelsDir, relative)
      if (!dest.exists()) {
        dest.parentFile?.mkdirs()
        if (!file.renameTo(dest)) file.copyTo(dest, overwrite = false)
      }
    }
    legacyModelsDir.deleteRecursively()
  }

  private fun pruneEmptyModelParents(start: File?) {
    var current = start
    val rootPath = modelsDir.canonicalPath
    while (current != null && current.exists() && current.canonicalPath != rootPath) {
      val children = current.listFiles()
      if (children == null || children.isNotEmpty()) break
      if (!current.delete()) break
      current = current.parentFile
    }
  }

  private fun readJson(file: File): JSONObject? = if (!file.exists()) null else runCatching { JSONObject(file.readText()) }.getOrNull()

  private fun writeJson(file: File, json: JSONObject) {
    file.parentFile?.mkdirs()
    writeTextAtomically(file, json.toString(2))
  }

  companion object {
    fun modelRelativePath(repo: String?, filename: String): String = if (repo.isNullOrBlank()) filename else "${repo.trim('/')}/$filename"

    fun isQuantToken(value: String): Boolean {
      val upper = value.uppercase()
      return upper.startsWith("Q") || upper.startsWith("F") || upper.startsWith("BF") || upper.startsWith("IQ")
    }

    fun parseQuant(filename: String): String? {
      val stem = filename.replace(Regex("\\.gguf$", RegexOption.IGNORE_CASE), "")
      return stem.split("-").asReversed().firstOrNull { isQuantToken(it) }
    }

    /**
     * Strip a trailing `-GGUF` repo suffix, preserving original case: `Bonsai-8B-gguf` → `Bonsai-8B`. Case-insensitive because publishers disagree on
     * it (`prism-ml` lowercases where most uppercase), and the layout is the same either way.
     *
     * Takes a repo *leaf*, not an `org/repo` slug and not a filename: the caller splits first, so this stays one string rule with one place to
     * change. The GGUF filename a repo publishes is derived from this stem, and so is the label shown when a model has no catalog row to be named
     * from, which is why both paths share it.
     */
    fun repoStem(repoName: String): String = if (repoName.endsWith("-GGUF", ignoreCase = true)) repoName.dropLast("-GGUF".length) else repoName

    fun modelStem(filename: String): String {
      val stem = filename.replace(Regex("\\.gguf$", RegexOption.IGNORE_CASE), "")
      val parts = stem.split("-")
      return if (parts.isNotEmpty() && isQuantToken(parts.last())) {
        parts.dropLast(1).joinToString("-")
      } else {
        stem
      }
    }

    fun normalizedModelStem(filename: String): String {
      var base = filename.replace(Regex("\\.gguf$", RegexOption.IGNORE_CASE), "")
      if (base.lowercase().startsWith("mmproj-")) base = base.drop("mmproj-".length)
      val parts = base.split("-")
      return if (parts.isNotEmpty() && isQuantToken(parts.last())) {
        parts.dropLast(1).joinToString("-").lowercase()
      } else {
        base.lowercase()
      }
    }

    private fun containedModelFile(candidate: File, rootCanonical: String): String? {
      val path = candidate.canonicalPath
      val inside = path == rootCanonical || path.startsWith(rootCanonical + File.separator)
      return if (candidate.isFile && candidate.length() > 0L && inside) candidate.absolutePath else null
    }

    internal fun resolveModelFile(storageKey: String, modelsRoot: File): String? =
      containedModelFile(File(modelsRoot, storageKey), modelsRoot.canonicalPath)

    fun resolveModelPath(storedPath: String, modelsRoot: File): String? {
      // A relative key with a repo path asserts that repo: resolve it there only, never by a filename walk that cannot tell one repo copy from
      // another. A bare filename asserts no repo, so it keeps the legacy walk below.
      val rootCanonical = modelsRoot.canonicalPath
      if (!storedPath.startsWith("/") && storedPath.contains('/')) {
        // Contained, not just named: dot segments in a stored key must not walk out of the repo or the models root it asserts.
        if (storedPath.split('/').any { it == "." || it == ".." }) return null
        return containedModelFile(File(modelsRoot, storedPath), rootCanonical)
      }
      val components = storedPath.split(File.separatorChar, '/').filter { it.isNotBlank() }
      val filename = components.lastOrNull()?.takeIf { it.isNotBlank() } ?: return null
      val modelsIndex = components.indexOfLast { it == "models" }
      if (modelsIndex >= 0 && modelsIndex + 1 < components.size) {
        // The tail names its own repo path under the current root: resolve it there only, never by a filename walk to another repo copy.
        val tail = components.drop(modelsIndex + 1).joinToString(File.separator)
        return containedModelFile(File(modelsRoot, tail), rootCanonical)
      }

      val matches = modelsNamed(filename, modelsRoot).filter { it.length() > 0L }
      return if (matches.size == 1) containedModelFile(matches.single(), rootCanonical) else null
    }

    private fun modelsNamed(filename: String, root: File): List<File> {
      if (!root.exists()) return emptyList()
      return root.walkTopDown().filter { it.isFile && it.extension.equals("gguf", ignoreCase = true) && it.name == filename }.toList()
    }
  }
}
