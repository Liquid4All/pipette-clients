@file:OptIn(ExperimentalSerializationApi::class)

package ai.liquid.pipette.plantypes

import kotlinx.serialization.ExperimentalSerializationApi
import kotlinx.serialization.KSerializer
import kotlinx.serialization.KeepGeneratedSerializer
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonTransformingSerializer

// The work payload a claim carries: pipette-mgmt's `crates/pipette-plan-types/src/cell/mod.rs` (`ClientRunSpec`), mirrored as iOS mirrors
// it in `ios/Pipette/Pipette/PlanTypes/Cell/Cell.swift`. This is the one point where a claim's opaque `spec` becomes typed; everything after it
// reads the typed value.
//
// Unlike the flag refs, the spec is not `deny_unknown_fields` in plan-types, so an unknown key is tolerated here too rather than tightened past what
// the crate does.

/**
 * The cell a claim asks for, ready to configure a run: the crate's `ClientRunSpec`.
 *
 * The flag groups are held in their flat wire form ([RuntimeFlagRef], [ModelFlagRef], [BenchmarkFlagRef]) where the crate holds the resolved
 * variants, as iOS holds them: the claim path reports each group's refusal by name, which needs the group decoded before it is resolved. [model] and
 * [runtime] are the Android subsets, so a spec naming a desktop or iOS runtime, or a format this app has no engine for, fails to decode.
 *
 * The crate's `is_compatible` is not mirrored beside it: every [Model] this client decodes is one [LlamacppApkPipette] loads, so the table would have
 * one answer. The rest of the crate's `validate` is, as [validate].
 */
@KeepGeneratedSerializer
@Serializable(with = ClientRunSpec.Serializer::class)
data class ClientRunSpec(
  /** The id alone, never a catalog address: [BenchmarkId] refuses a `/` or whitespace at decode, as the crate's does. */
  val benchmark: BenchmarkId,
  val model: Model,
  val runtime: Runtime,
  @SerialName("runtime_flags") val runtimeFlags: RuntimeFlagRef? = null,
  /** Eval-only, as the crate's are. */
  @SerialName("model_flags") val modelFlags: ModelFlagRef? = null,
  /** The readiness gate this cell runs under, on the timing cells alone. */
  @SerialName("benchmark_flags") val benchmarkFlags: BenchmarkFlagRef? = null,
) {
  /**
   * Refuses [runtimeFlags] keyed on another runtime and model than this spec's: the crate's `ClientRunSpec::validate`, which a claim runs before
   * anything else. The flags resolve on their own axes alone, so without this a spec could hand a `gguf_text` cell the knobs of a `gguf_vision` one.
   */
  fun validate() {
    val flags = runtimeFlags ?: return
    val runtimeType = RuntimeType.of(runtime)
    val modelType = ModelType.of(model)
    if (flags.runtimeType != runtimeType || flags.modelType != modelType) {
      throw RunSpecError.RuntimeFlagsForAnotherPair(flags.runtimeType, flags.modelType, runtimeType, modelType)
    }
  }

  /**
   * Every group's key is written, `null` when unset, as the crate's `#[serde(default)]` fields serialize, where [PlanJson] would leave an unset one
   * out: so a spec this client writes is the shape a Rust client writes, its keys in the crate's field order. Decode accepts the key absent or
   * `null`.
   */
  object Serializer :
    KSerializer<ClientRunSpec> by object : JsonTransformingSerializer<ClientRunSpec>(generatedSerializer()) {
      private val groups = setOf("runtime_flags", "model_flags", "benchmark_flags")

      override fun transformSerialize(element: JsonElement): JsonElement {
        val fields = element as? JsonObject ?: return element
        val names = (0 until descriptor.elementsCount).map(descriptor::getElementName)
        return JsonObject(names.mapNotNull { name -> (fields[name] ?: JsonNull.takeIf { name in groups })?.let { name to it } }.toMap())
      }
    }
}

/** Why no host can run a [ClientRunSpec]: the crate's `RunSpecError`. Names types, never a model or a runtime, since either may carry a token. */
sealed class RunSpecError(message: String) : IllegalArgumentException(message) {
  class RuntimeFlagsForAnotherPair(val flagsRuntime: RuntimeType, val flagsModel: ModelType, val runtime: RuntimeType, val model: ModelType) :
    RunSpecError("`runtime_flags` are for `$flagsRuntime` × `$flagsModel`, and the spec is `$runtime` × `$model`")
}
