@file:OptIn(ExperimentalSerializationApi::class)

package ai.liquid.pipette.plantypes

import kotlinx.serialization.ExperimentalSerializationApi
import kotlinx.serialization.KSerializer
import kotlinx.serialization.KeepGeneratedSerializer
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable

// The per-cell generation flags: pipette-mgmt's `crates/pipette-plan-types/src/cell/model_flags.rs`, mirrored as iOS mirrors it in
// `ios/Pipette/Pipette/PlanTypes/Cell/ModelFlags.swift`, narrowed to the two model formats the llama.cpp engine loads. Shared decode machinery is
// `FlagDecoding.kt`.

/** Resolving a [ModelFlagRef] failed: the `(benchmark, model)` pair names no cell this client carries model flags for, or one without such a knob. */
sealed class ModelFlagsError(message: String) : IllegalArgumentException(message) {
  /**
   * Model flags apply to eval cells alone, so any other benchmark is refused here; so is an eval on a format this app has no engine for (`mlx`,
   * `torch`), which the crate has a variant for and Android does not.
   */
  class NoSuchCombination(val benchmark: BenchmarkType, val model: ModelType) :
    ModelFlagsError("no model flags defined for ${model.wire} on ${benchmark.wire}")

  /** A knob was set on a cell whose variant has no field for it. */
  class KnobNotAllowed(val knob: String, val benchmark: BenchmarkType, val model: ModelType) :
    ModelFlagsError("$knob is not a valid model flag for ${model.wire} on ${benchmark.wire}")
}

/**
 * How much a reasoning model is asked to think: the crate's `ReasoningEffort`, the `reasoning_effort` its chat template reads, which gpt-oss renders
 * as `Reasoning: <effort>`. No `none`, as the crate has none: vLLM refuses it and llama-server turns thinking off instead, so the one word would name
 * two different runs.
 *
 * The app's own `ai.liquid.pipette.ReasoningEffort` spells the same three words for the app's own model flags; the two stay apart until the engine
 * wiring (#1759) settles which one the engine reads.
 */
@Serializable
enum class ReasoningEffort {
  @SerialName("low") LOW,
  @SerialName("medium") MEDIUM,
  @SerialName("high") HIGH;

  /** The spelling the wire carries, read off the serial names so there is no second list to drift. */
  val wire: String
    get() = serializer().descriptor.getElementName(ordinal)

  override fun toString(): String = wire
}

/**
 * Per-cell model-generation flags: the crate's `ModelFlags`, one variant per `(benchmark, model)` cell that carries flags, narrowed to the two this
 * app's engine loads. Generation flags shape the chat-templated eval path alone, so every variant is `eval…`.
 *
 * `EvalMlx` and `EvalTorch` are not modelled: there is no MLX or torch engine on Android, so a claim naming one is refused at [ModelFlagRef.resolve]
 * rather than carried to an engine that cannot exist. These attach to the cell, never to [Model], which stays identity-only. Authored flat via
 * [ModelFlagRef].
 */
sealed interface ModelFlags {
  /** The `(benchmark, model)` cell this variant encodes: the crate's `axes()`. */
  val axes: Pair<BenchmarkType, ModelType>

  /** The `enable_thinking` chat-template override, if set. Null is not "no thinking": the kwarg is left out and the engine's own default applies. */
  val enableThinking: Boolean?

  /** The effort a reasoning model is asked for, if set: the crate's `reasoning_effort()`. Only the llama.cpp text cell carries one here. */
  val reasoningEffort: ReasoningEffort?
    get() = null

  /** `eval` on a GGUF text model: thinking and reasoning effort both. */
  data class EvalGgufText(override val enableThinking: Boolean?, override val reasoningEffort: ReasoningEffort? = null) : ModelFlags {
    override val axes: Pair<BenchmarkType, ModelType>
      get() = BenchmarkType.EVAL to ModelType.GGUF_TEXT
  }

  /** `eval` on a GGUF vision model: thinking alone, as the crate gives it. */
  data class EvalGgufVision(override val enableThinking: Boolean?) : ModelFlags {
    override val axes: Pair<BenchmarkType, ModelType>
      get() = BenchmarkType.EVAL to ModelType.GGUF_VISION
  }

  /** `vlm_eval` on a GGUF vision model: thinking alone, as the crate gives it. */
  data class VlmEvalGgufVision(override val enableThinking: Boolean?) : ModelFlags {
    override val axes: Pair<BenchmarkType, ModelType>
      get() = BenchmarkType.VLM_EVAL to ModelType.GGUF_VISION
  }

  /** Whether this entry applies to a cell running `benchmark` on `model`: the crate's `matches`. */
  fun matches(benchmark: BenchmarkType, model: Model): Boolean = axes == (benchmark to ModelType.of(model))

  /**
   * Wire-form canonical string for cell identity, the crate's `canonical_string`: each knob set, as `<knob>=<value>`, joined by `,` with
   * `enable_thinking` first; null when none is. Its spelling is load-bearing for row hashing.
   */
  val canonicalString: String?
    get() =
      listOfNotNull(enableThinking?.let { "enable_thinking=${if (it) "true" else "false"}" }, reasoningEffort?.let { "reasoning_effort=${it.wire}" })
        .takeIf { it.isNotEmpty() }
        ?.joinToString(",")

  /**
   * The `model_flags` value a submission carries, the crate's `submission_string`. The knobs affect eval scoring alone, so every other kind reports
   * nothing: carrying a flag on a throughput row would split warehouse joins on a value that had no effect. Exhaustive, as the crate's `match` is, so
   * a new kind forces a decision.
   */
  fun submissionString(benchmarkType: BenchmarkType): String? =
    when (benchmarkType) {
      BenchmarkType.EVAL,
      BenchmarkType.VLM_EVAL -> canonicalString
      BenchmarkType.PREFILL_THROUGHPUT,
      BenchmarkType.DECODE_THROUGHPUT,
      BenchmarkType.END_TO_END_LATENCY,
      BenchmarkType.MAX_MEMORY_USAGE,
      BenchmarkType.VL_THROUGHPUT,
      BenchmarkType.VL_MAX_MEMORY,
      BenchmarkType.VL_SPEC_DECODE -> null
    }
}

/** Flat wire form of [ModelFlags], the crate's `ModelFlagRef`. No runtime axis: the pair that selects a variant is `(benchmark, model)`. */
@KeepGeneratedSerializer
@Serializable(with = ModelFlagRef.Serializer::class)
data class ModelFlagRef(
  @SerialName("benchmark_type") val benchmarkType: BenchmarkType,
  @SerialName("model_type") val modelType: ModelType,
  @SerialName("enable_thinking") val enableThinking: @Serializable(StrictBoolean::class) Boolean? = null,
  @SerialName("reasoning_effort") val reasoningEffort: ReasoningEffort? = null,
) {
  /** Flatten resolved flags back onto their cell: the crate's `From<ModelFlags>`. */
  constructor(
    flags: ModelFlags
  ) : this(
    benchmarkType = flags.axes.first,
    modelType = flags.axes.second,
    enableThinking = flags.enableThinking,
    reasoningEffort = flags.reasoningEffort,
  )

  /**
   * The typed flags this cell carries: the crate's `TryFrom<ModelFlagRef>`, narrowed to the formats this app loads. Its arms exist for `eval` alone,
   * since a timing cell has no generation to shape; a `reasoning_effort` on a variant with no field for it is refused by name.
   */
  fun resolve(): ModelFlags = VARIANTS[benchmarkType to modelType]?.invoke(this) ?: throw ModelFlagsError.NoSuchCombination(benchmarkType, modelType)

  /** The crate's `deny_reasoning_effort`. */
  private fun denyReasoningEffort() {
    if (reasoningEffort != null) throw ModelFlagsError.KnobNotAllowed("reasoning_effort", benchmarkType, modelType)
  }

  /** `deny_unknown_fields`, as the crate's ref is. */
  object Serializer : KSerializer<ModelFlagRef> by DenyUnknownFields(generatedSerializer())

  companion object {
    /** Each variant by the `(benchmark, model)` pair it is keyed on: the arms of [resolve], one table so the contract test reads what it accepts. */
    internal val VARIANTS: Map<Pair<BenchmarkType, ModelType>, (ModelFlagRef) -> ModelFlags> =
      mapOf(
        (BenchmarkType.EVAL to ModelType.GGUF_TEXT) to { ref -> ModelFlags.EvalGgufText(ref.enableThinking, ref.reasoningEffort) },
        (BenchmarkType.EVAL to ModelType.GGUF_VISION) to
          { ref ->
            ref.denyReasoningEffort()
            ModelFlags.EvalGgufVision(ref.enableThinking)
          },
        (BenchmarkType.VLM_EVAL to ModelType.GGUF_VISION) to
          { ref ->
            ref.denyReasoningEffort()
            ModelFlags.VlmEvalGgufVision(ref.enableThinking)
          },
      )
  }
}
