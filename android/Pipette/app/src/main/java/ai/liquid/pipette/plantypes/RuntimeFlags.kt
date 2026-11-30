@file:OptIn(ExperimentalSerializationApi::class)

package ai.liquid.pipette.plantypes

import kotlinx.serialization.ExperimentalSerializationApi
import kotlinx.serialization.KSerializer
import kotlinx.serialization.KeepGeneratedSerializer
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonObject

// The runtime-flag wire forms, and the resolution their `TryFrom` impls perform: pipette-mgmt's
// `crates/pipette-plan-types/src/cell/runtime_flags.rs`, mirrored as iOS mirrors it in `ios/Pipette/Pipette/PlanTypes/Cell/RuntimeFlags.swift`.
// Shared decode machinery is `FlagDecoding.kt`.
//
// Modelled as types rather than as name lists beside a map: the fields a ref may carry are its properties, and the knobs a cell accepts are the ones
// its resolved variant holds, so neither can drift from the decoder. Still a hand-maintained mirror: the app links no Rust, so nothing here fails to
// compile when plan-types gains a knob.
//
// It mirrors a subset. The axes are complete ([RuntimeType] in `Runtime.kt`, [ModelType] in `Model.kt`, [BenchmarkType] in `Benchmark.kt`), so an
// unrecognized spelling fails to decode here exactly as it does there; the knobs are only the four an apk variant materializes. Every other knob the
// crate declares is not declared here, so it is refused as an unknown field rather than as a knob the cell does not carry.

/**
 * The `(benchmark, runtime, model)` triple a flags variant is keyed on: the tuple the crate's `RuntimeFlags::axes()` returns. Plan-types names none.
 * Printed in wire words, as a plan spells the axes, so a refusal names `eval` rather than the Kotlin constant.
 */
data class FlagAxes(val benchmark: BenchmarkType, val runtime: RuntimeType, val model: ModelType) {
  override fun toString(): String = "${benchmark.wire} × ${runtime.wire} × ${model.wire}"
}

/**
 * `variants` by `key`, refusing a key two of them share: each table of flag variants is built this way, so a duplicated row fails loudly when the
 * table loads rather than being dropped, as `associateBy` would drop all but the last.
 */
internal fun <K, V> uniquelyKeyed(variants: List<V>, key: (V) -> K): Map<K, V> =
  variants.groupBy(key).mapValues { (axes, rows) -> rows.singleOrNull() ?: error("${rows.size} flag variants are keyed on $axes") }

/** The keys a submission value removes, the crate's `AXIS_KEYS`: the result names its cell in its own columns. */
private val AXIS_KEYS = setOf("runtime_type", "model_type", "benchmark_type")

/**
 * A flat ref's knobs as a submission carries them: the axes removed and the keys sorted at every depth, objects inside arrays included. Sorted
 * because mgmt stores the value through `canonicalize_flags`, which sorts every object's keys so equal flags are equal bytes and hash alike; writing
 * it sorted here means the stored value is the string this client sent.
 */
internal fun submissionValue(flat: JsonElement): String = sorted(JsonObject((flat as? JsonObject).orEmpty() - AXIS_KEYS)).toString()

private fun sorted(value: JsonElement): JsonElement =
  when (value) {
    is JsonObject -> JsonObject(value.toSortedMap().mapValues { sorted(it.value) })
    is JsonArray -> JsonArray(value.map(::sorted))
    else -> value
  }

/**
 * Flat wire form of [RuntimeFlags], the crate's `RuntimeFlagRef`: the three axes, required, and every knob optional.
 *
 * Read on the way in (a claim's `runtime_flags`) and written on the way out: an engine starts from the ref its request resolves to, overlays the
 * values it supplied, and converts back, so the flags a result reports route and validate like an authored entry. The knobs are `UInt`, as the
 * crate's `Option<u32>` is, so a negative, a fraction or a value past `u32::MAX` is refused at decode.
 */
@KeepGeneratedSerializer
@Serializable(with = RuntimeFlagRef.Serializer::class)
data class RuntimeFlagRef(
  @SerialName("benchmark_type") val benchmarkType: BenchmarkType,
  @SerialName("runtime_type") val runtimeType: RuntimeType,
  @SerialName("model_type") val modelType: ModelType,
  @SerialName("number_gpu_layers") val numberGpuLayers: @Serializable(StrictUInt::class) UInt? = null,
  @SerialName("ctx_size") val ctxSize: @Serializable(StrictUInt::class) UInt? = null,
  /** llama's `n_ubatch`, the prefill chunk. */
  @SerialName("n_ubatch") val nUbatch: @Serializable(StrictUInt::class) UInt? = null,
  /** How the weights reach memory, via llama's `load_mode`: an in-process load setting, which is why the `mmap` boolean is refused in its favor. */
  @SerialName("load_mode") val loadMode: LlamacppLoadMode? = null,
) {
  /** Flatten resolved flags back onto their cell, the crate's `From<RuntimeFlags>`. The variant carries its own axes, so none are passed in. */
  constructor(
    flags: RuntimeFlags
  ) : this(flags.axes.benchmark, flags.axes.runtime, flags.axes.model, flags.numberGpuLayers, flags.ctxSize, flags.nUbatch, flags.loadMode)

  /**
   * Route the set knobs into the one variant this triple names: the crate's `TryFrom<RuntimeFlagRef>`, narrowed to the apk arms. Every knob a ref
   * declares is one every apk variant carries, so there is nothing to refuse per knob: the ref's field set is the permitted set. The crate refuses
   * `threads` and `swa_full` on these cells, since the `ee_llama_model_load` shim derives the one and does not take the other; neither is declared
   * here, so both fail earlier, as unknown fields.
   */
  fun resolve(): RuntimeFlags {
    val axes = FlagAxes(benchmarkType, runtimeType, modelType)
    val variant = RuntimeFlags.APK_VARIANTS[axes] ?: throw RuntimeFlagsError.NoSuchCombination(axes)
    return variant(numberGpuLayers, ctxSize, nUbatch, loadMode)
  }

  /** `deny_unknown_fields`, as the crate's ref is. */
  object Serializer : KSerializer<RuntimeFlagRef> by DenyUnknownFields(generatedSerializer())
}

/**
 * Resolving a [RuntimeFlagRef] into [RuntimeFlags] failed. Android subset: a triple with no variant this client has. The crate's knob refusals
 * (`KnobNotAllowed`, the `raw` and speculation arms) have nothing to refuse here, since an apk variant carries every knob an Android ref declares.
 */
sealed class RuntimeFlagsError(message: String) : IllegalArgumentException(message) {
  class NoSuchCombination(val axes: FlagAxes) : RuntimeFlagsError("no runtime flags defined for $axes")
}

/**
 * The resolved `RuntimeFlags` variant for an Android cell, carrying exactly the knobs plan-types declares on it: one case per crate variant of
 * `llamacpp_apk_pipette`, named for it. Keyed on all three axes, as upstream keys them, so an axis check, a flatten and a submission value are
 * complete rather than family-deep.
 *
 * The apk family is its own in the crate, apart from iOS's, because the two apps ship independently and a knob may reach one platform first. Every
 * desktop and iOS variant is left out: a claim naming one is for a runtime this device cannot be.
 */
sealed interface RuntimeFlags {
  /** The `(benchmark, runtime, model)` triple this variant belongs to: the crate's `RuntimeFlags::axes()`. */
  val axes: FlagAxes

  /** How many layers to offload. Null leaves the engine's own default in place, which is what an absent `Option` means on the Rust side. */
  val numberGpuLayers: UInt?

  /** The context window this cell asks for; null lets the engine size it from the benchmark. */
  val ctxSize: UInt?

  /** The prefill chunk this cell asks for, llama's `n_ubatch`. */
  val nUbatch: UInt?

  /** How this cell asks for the weights to be loaded, via llama's `load_mode`. */
  val loadMode: LlamacppLoadMode?

  /** Whether this entry applies to a cell running `benchmark` on `runtime` with `model`, all three axes matching: the crate's `matches`. */
  fun matches(benchmark: BenchmarkType, runtime: Runtime, model: Model): Boolean =
    axes == FlagAxes(benchmark, RuntimeType.of(runtime), ModelType.of(model))

  /** The knobs alone as JSON, axes removed: the crate's `submission_value`, what a result carries as `runtime_flags`. */
  fun submissionValue(): String = submissionValue(PlanJson.encodeToJsonElement(RuntimeFlagRef.serializer(), RuntimeFlagRef(this)))

  data class PrefillThroughputLlamacppApkPipetteGgufText(
    override val numberGpuLayers: UInt?,
    override val ctxSize: UInt?,
    override val nUbatch: UInt?,
    override val loadMode: LlamacppLoadMode?,
  ) : RuntimeFlags {
    override val axes: FlagAxes
      get() = FlagAxes(BenchmarkType.PREFILL_THROUGHPUT, RuntimeType.LLAMACPP_APK_PIPETTE, ModelType.GGUF_TEXT)
  }

  data class DecodeThroughputLlamacppApkPipetteGgufText(
    override val numberGpuLayers: UInt?,
    override val ctxSize: UInt?,
    override val nUbatch: UInt?,
    override val loadMode: LlamacppLoadMode?,
  ) : RuntimeFlags {
    override val axes: FlagAxes
      get() = FlagAxes(BenchmarkType.DECODE_THROUGHPUT, RuntimeType.LLAMACPP_APK_PIPETTE, ModelType.GGUF_TEXT)
  }

  data class MaxMemoryUsageLlamacppApkPipetteGgufText(
    override val numberGpuLayers: UInt?,
    override val ctxSize: UInt?,
    override val nUbatch: UInt?,
    override val loadMode: LlamacppLoadMode?,
  ) : RuntimeFlags {
    override val axes: FlagAxes
      get() = FlagAxes(BenchmarkType.MAX_MEMORY_USAGE, RuntimeType.LLAMACPP_APK_PIPETTE, ModelType.GGUF_TEXT)
  }

  data class EndToEndLatencyLlamacppApkPipetteGgufText(
    override val numberGpuLayers: UInt?,
    override val ctxSize: UInt?,
    override val nUbatch: UInt?,
    override val loadMode: LlamacppLoadMode?,
  ) : RuntimeFlags {
    override val axes: FlagAxes
      get() = FlagAxes(BenchmarkType.END_TO_END_LATENCY, RuntimeType.LLAMACPP_APK_PIPETTE, ModelType.GGUF_TEXT)
  }

  data class EvalLlamacppApkPipetteGgufText(
    override val numberGpuLayers: UInt?,
    override val ctxSize: UInt?,
    override val nUbatch: UInt?,
    override val loadMode: LlamacppLoadMode?,
  ) : RuntimeFlags {
    override val axes: FlagAxes
      get() = FlagAxes(BenchmarkType.EVAL, RuntimeType.LLAMACPP_APK_PIPETTE, ModelType.GGUF_TEXT)
  }

  /** gguf_vision has the vision throughput cell alone on the apk: no `vl_max_memory`, and no corpus cell, since the engine has no drafter. */
  data class VlThroughputLlamacppApkPipetteGgufVision(
    override val numberGpuLayers: UInt?,
    override val ctxSize: UInt?,
    override val nUbatch: UInt?,
    override val loadMode: LlamacppLoadMode?,
  ) : RuntimeFlags {
    override val axes: FlagAxes
      get() = FlagAxes(BenchmarkType.VL_THROUGHPUT, RuntimeType.LLAMACPP_APK_PIPETTE, ModelType.GGUF_VISION)
  }

  companion object {
    /**
     * Each apk variant by the triple it is keyed on, built from the four knobs every one of them carries: the arms of [RuntimeFlagRef.resolve], one
     * table so a new variant is one row rather than a matched arm and an axes case that could disagree.
     */
    internal val APK_VARIANTS: Map<FlagAxes, (UInt?, UInt?, UInt?, LlamacppLoadMode?) -> RuntimeFlags> =
      listOf<(UInt?, UInt?, UInt?, LlamacppLoadMode?) -> RuntimeFlags>(
          ::PrefillThroughputLlamacppApkPipetteGgufText,
          ::DecodeThroughputLlamacppApkPipetteGgufText,
          ::MaxMemoryUsageLlamacppApkPipetteGgufText,
          ::EndToEndLatencyLlamacppApkPipetteGgufText,
          ::EvalLlamacppApkPipetteGgufText,
          ::VlThroughputLlamacppApkPipetteGgufVision,
        )
        .let { variants -> uniquelyKeyed(variants) { it(null, null, null, null).axes } }
  }
}
