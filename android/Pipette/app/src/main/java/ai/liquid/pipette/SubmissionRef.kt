package ai.liquid.pipette

import ai.liquid.pipette.plantypes.BenchmarkFlagRef
import ai.liquid.pipette.plantypes.BenchmarkFlags
import ai.liquid.pipette.plantypes.BenchmarkType
import ai.liquid.pipette.plantypes.GgufText as PlanGgufText
import ai.liquid.pipette.plantypes.GgufTextSource
import ai.liquid.pipette.plantypes.GgufVision as PlanGgufVision
import ai.liquid.pipette.plantypes.GgufVisionSource
import ai.liquid.pipette.plantypes.HfOrg as PlanHfOrg
import ai.liquid.pipette.plantypes.HfRepo as PlanHfRepo
import ai.liquid.pipette.plantypes.HfRepoName as PlanHfRepoName
import ai.liquid.pipette.plantypes.HfRevision as PlanHfRevision
import ai.liquid.pipette.plantypes.LlamacppApkPipette
import ai.liquid.pipette.plantypes.LlamacppApkPipetteFlavor
import ai.liquid.pipette.plantypes.LlamacppLoadMode as PlanLoadMode
import ai.liquid.pipette.plantypes.Model as PlanModel
import ai.liquid.pipette.plantypes.ModelType
import ai.liquid.pipette.plantypes.NonEmptyString
import ai.liquid.pipette.plantypes.PlanJson
import ai.liquid.pipette.plantypes.PositiveSeconds
import ai.liquid.pipette.plantypes.ReadinessOverrides
import ai.liquid.pipette.plantypes.RepoSubpath
import ai.liquid.pipette.plantypes.RepositoryUrl
import ai.liquid.pipette.plantypes.Runtime
import ai.liquid.pipette.plantypes.RuntimeFlagRef as PlanRuntimeFlagRef
import ai.liquid.pipette.plantypes.RuntimeType
import ai.liquid.pipette.plantypes.SourceRepository
import ai.liquid.pipette.plantypes.canonicalJson
import ai.liquid.pipette.plantypes.submissionValue

/**
 * Builds the `model_descriptor` / `runtime_descriptor` / `runtime_flags` / `benchmark_flags` submission strings: the full, lossless typed spec for
 * the model and runtime that produced a run, plus the harness configuration it ran under.
 *
 * Each is a plan-types mirror value (`plantypes/`) rendered as a canonical JSON **string**, not a nested object. The management server never
 * interprets the schema; it canonicalizes each string (object keys sorted, whitespace stripped) before storing, and rejects a present-but-invalid
 * descriptor with `400`. Building them from the mirror means the shapes are the crate's `Model` / `Runtime` / flag refs by construction rather than
 * by a second hand-written spelling, and rendering through [canonicalJson] (or the mirror's own `submissionValue`, which sorts the same way) keeps
 * them byte-identical to what iOS and the CLI send for the same values.
 *
 * The inputs stay the app's own types (the manifest [Model], the app's [RuntimeFlagRef], [ReadinessPolicy]): those carry app-local behavior (engine
 * defaults, refused knobs, an unknown load mode kept verbatim) that is no part of the wire, so the conversion happens here, at the edge.
 */
object SubmissionRef {
  /** The llama.cpp build target the Android pipette app runs on: the single member of the plan-types `LlamacppApkPipetteFlavor` enum. */
  val ANDROID_FLAVOR: LlamacppApkPipetteFlavor = LlamacppApkPipetteFlavor.ANDROID_ARM64_V8

  /** The canonical upstream llama.cpp repo, scheme-less per the plan-types `RepositoryUrl` sanitizer: matches iOS `Runtime.llamaCppRepositoryUrl`. */
  const val LLAMACPP_REPOSITORY_URL = "github.com/ggml-org/llama.cpp"

  /**
   * Recover the Hugging Face coordinate for a legacy cell from the run's [modelName] (the HF `org/repo_name` slug), on-disk [modelFilename], and
   * optional [mmprojFilename] (present means a VL model). Null when the coordinate is incomplete (an imported file with no HF slug, or a
   * model/projector filename that isn't a valid `*.gguf`), so a source-less legacy cell elides `model_descriptor` rather than sending an invalid
   * descriptor the server would reject with `400` (mirrors iOS).
   *
   * Public rather than an internal step of a descriptor helper because the caller needs the model itself, not just its rendering: `model_descriptor`
   * and `model_flags` are two fields off one coordinate, and building it twice would let them disagree.
   */
  fun typedModelOrNull(modelName: String, modelFilename: String, mmprojFilename: String?): Model? {
    val repo = HfRepo.parseSlugOrNull(modelName)
    val filename = GgufFilename.parseOrNull(modelFilename)
    if (repo == null || filename == null) return null
    return if (mmprojFilename == null) {
      Model.GgufText(HfGgufText(repo, filename))
    } else {
      GgufFilename.parseOrNull(mmprojFilename)?.let { mmproj -> Model.GgufVision(HfGgufVision(repo, filename, mmproj)) }
    }
  }

  /**
   * The mirror's [PlanModel] for an app [Model]: a HuggingFace-sourced `gguf_text` or `gguf_vision`. Identity only, as the crate's `Model` is, so the
   * app model's flags do not travel here (they are [modelFlagsOrNull]'s), and neither does the auth requirement.
   *
   * Cannot fail for a model [typedModelOrNull] built: the app's `GgufFilename` rule is a single segment of the characters a `RepoSubpath` takes, and
   * the org and repo-name rules are the crate's on both sides.
   */
  fun planModel(model: Model): PlanModel =
    when (model) {
      is Model.GgufText -> PlanGgufText(GgufTextSource.HuggingFace(planRepo(model.model.repo), RepoSubpath.of(model.model.filename.value)))
      is Model.GgufVision ->
        PlanGgufVision(
          GgufVisionSource.HuggingFace(
            repo = planRepo(model.model.repo),
            model = RepoSubpath.of(model.model.filename.value),
            mmproj = RepoSubpath.of(model.model.mmprojFilename.value),
          )
        )
    }

  /**
   * `model_descriptor` for an already-typed [Model]: the mirror's tagged shape (`type` + `source` sub-tag + the flattened HF coordinate). A
   * slug-reconstructed repo carries no `revision`, and the mirror never writes an auth token, so neither appears (matches iOS).
   */
  fun model(model: Model): String = canonicalJson(PlanJson.encodeToJsonElement(PlanModel.serializer(), planModel(model)))

  /**
   * `runtime_descriptor`: the engine identity as the mirror's [LlamacppApkPipette], the in-process llama.cpp surface the app runs. Carries the
   * flattened `SourceRepository` (`repository_url` + `repository_version`, the latter the same lossless string submitted as `runtime_version`) plus
   * the [ANDROID_FLAVOR] target. Runtime load knobs are NOT part of the descriptor: they ship separately as `runtime_flags` (see [runtimeFlags]).
   *
   * An empty [version] is not a build anyone can name, and the crate's `NonEmptyString` refuses it; every engine reports a non-empty string (a
   * placeholder such as `native-unavailable` when it has nothing better), so the refusal is not reached.
   */
  fun runtime(version: String): String {
    val runtime: Runtime = LlamacppApkPipette(SourceRepository(RepositoryUrl.of(LLAMACPP_REPOSITORY_URL), NonEmptyString.of(version)), ANDROID_FLAVOR)
    return canonicalJson(PlanJson.encodeToJsonElement(Runtime.serializer(), runtime))
  }

  /**
   * `runtime_flags`: the llama.cpp load knobs as the cell resolved them, the mirror's `RuntimeFlagRef` carrying the knobs [RuntimeFlagRef.resolve]
   * produced, rendered as the crate's `submission_value` (axes removed, keys sorted). The payload's `runtime_flags` is documented to carry exactly
   * this: "canonical JSON of the run's RuntimeFlags in its flat wire form ... plan entry plus whatever the client derived".
   *
   * The same form iOS submits, but not the same key set: an Android cell carries `number_gpu_layers` / `ctx_size` / `n_ubatch` / `load_mode`, where
   * an iOS one also carries `threads` and `swa_full`. That is the engines differing, not the encoders: plan-types declares neither knob for
   * `llamacpp_apk_pipette`, and a cell authoring one is refused before it runs.
   *
   * Resolved rather than authored, and that is the whole point: a knob this engine defaulted is indistinguishable in the record from a knob a cell
   * asked for, so a reader can reproduce the run without knowing which client version chose what.
   *
   * Fixed apk/text axes are passed to [planRuntimeFlagsOrNull] and stripped by `submissionValue`, since the payload already names the cell through
   * its descriptors and benchmark id. Knobs the mirror cannot hold (a negative `number_gpu_layers`, which the UI's signed field allows and llama.cpp
   * reads as "all", or the refused and unrecognized knobs a cell is failed for before it runs) are rendered from the app's own knob set with the same
   * [canonicalJson], so the string carries what the engine was given rather than dropping it.
   */
  fun runtimeFlags(flags: RuntimeFlagRef): String {
    val ref = planRuntimeFlagsOrNull(flags) ?: return canonicalJson(jsonElementOf(flags.toJson()))
    return submissionValue(PlanJson.encodeToJsonElement(PlanRuntimeFlagRef.serializer(), ref))
  }

  /**
   * The mirror's flat ref for [flags], or null when a knob does not fit it: a value outside the crate's `u32`, a key plan-types refuses on this
   * runtime, or a load mode this build could not read.
   */
  fun planRuntimeFlagsOrNull(flags: RuntimeFlagRef): PlanRuntimeFlagRef? {
    val knobs = listOf(flags.numberGpuLayers, flags.ctxSize, flags.nUbatch)
    val fits = flags.refused.isEmpty() && flags.unknownLoadMode == null && knobs.none { it != null && it < 0 }
    return if (!fits) {
      null
    } else {
      PlanRuntimeFlagRef(
        benchmarkType = BenchmarkType.PREFILL_THROUGHPUT,
        runtimeType = RuntimeType.LLAMACPP_APK_PIPETTE,
        modelType = ModelType.GGUF_TEXT,
        numberGpuLayers = flags.numberGpuLayers?.toUInt(),
        ctxSize = flags.ctxSize?.toUInt(),
        nUbatch = flags.nUbatch?.toUInt(),
        loadMode = flags.loadMode?.let { mode -> PlanLoadMode.entries.first { it.wire == mode.wire } },
      )
    }
  }

  /**
   * `benchmark_flags`: what the *harness* ran under, as opposed to `runtime_flags` (how the engine was loaded). The mirror's `BenchmarkFlagRef`
   * carrying the resolved [policy] as its `readiness` block on gated cells and the optional [attemptTimeoutSeconds], rendered as the crate's
   * `submission_value`.
   *
   * Resolved, not authored. Readiness is decided entirely client-side, so this is the only record of it the server ever sees: without it a waived
   * thermal gate is invisible in a result and a reader has to infer the gate state from the very numbers they are trying to interpret.
   *
   * Null for a cell kind the mirror has no apk variant for, or when the variant resolves to `{}`: **eval** has no apk variant, and
   * **max_memory_usage** carries only `attempt_timeout_seconds` (no readiness block), so with no timeout override it resolves empty and is omitted,
   * matching `resolved_flags` / `reports_nothing` in `pipette-cli/src/run.rs`. Android's between-cell gate does run before both, so the omission
   * means "nothing to report in this schema", not "no wait happened". The variant is chosen by [benchmarkType] alone, its model axis being the one
   * that kind runs on here: the axes never reach the string, and keying on the run's model too would drop the field for a pairing the app does not
   * offer rather than report it.
   *
   * [ReadinessPolicy.maxWaitSecs] is never negative (the gate's deadline saturates rather than wraps); a negative one would be a bug upstream and is
   * refused rather than written as a wrapped `u64`.
   */
  fun benchmarkFlagsOrNull(benchmarkType: BenchmarkType, policy: ReadinessPolicy, attemptTimeoutSeconds: PositiveSeconds? = null): String? {
    val axes = BenchmarkFlags.APK_VARIANTS.keys.firstOrNull { it.benchmark == benchmarkType } ?: return null
    require(policy.maxWaitSecs >= 0) { "negative readiness deadline: ${policy.maxWaitSecs}" }
    val readiness =
      if (benchmarkType == BenchmarkType.MAX_MEMORY_USAGE) {
        null
      } else {
        ReadinessOverrides(maxWaitSecs = policy.maxWaitSecs.toULong(), skipThermal = policy.skipThermal)
      }
    return BenchmarkFlagRef(
        benchmarkType = axes.benchmark,
        runtimeType = axes.runtime,
        modelType = axes.model,
        attemptTimeoutSeconds = attemptTimeoutSeconds,
        readiness = readiness,
      )
      .resolve()
      .submissionValue()
      .takeIf { it != "{}" }
  }

  /** The flattened plan-types `HfRepo`: `org` + `repo_name`, plus `revision` when the repo pins one (absent `revision` emits no key). */
  private fun planRepo(repo: HfRepo): PlanHfRepo =
    PlanHfRepo(PlanHfOrg.of(repo.org.value), PlanHfRepoName.of(repo.repoName.value), revision = repo.revision?.let { PlanHfRevision.of(it.value) })
}
