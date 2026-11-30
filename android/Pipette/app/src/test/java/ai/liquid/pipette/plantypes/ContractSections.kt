package ai.liquid.pipette.plantypes

import kotlinx.serialization.KSerializer
import kotlinx.serialization.descriptors.PolymorphicKind
import kotlinx.serialization.descriptors.SerialKind
import kotlinx.serialization.descriptors.elementNames
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive

/**
 * How each contract section is read and written back, as this client reads and writes it: the Kotlin counterpart of `ContractTests.swift`'s
 * `roundTrip(_:)` switch, kept apart from [ContractTest]'s machinery so each mirrored section is one entry here.
 */
object ContractSections {

  /** How `file`'s section is read and written back. */
  fun roundTrip(file: String): (String) -> String =
    when (file.substringBefore('/')) {
      "runtime" -> through(Runtime.serializer())
      "device" -> through(DeviceInfo.serializer())
      "eval_completion" -> through(BenchmarkEvalCompletion.serializer())
      "failure_code" -> through(FailureCode.serializer())
      "model" -> through(Model.serializer())
      // As a claim reads it: the flat ref, resolved to typed flags, and the ref those flags flatten back to.
      "model_flags" -> resolved(ModelFlagRef.serializer(), ModelFlagRef::resolve, ::ModelFlagRef)
      "runtime_flags" -> resolved(RuntimeFlagRef.serializer(), RuntimeFlagRef::resolve, ::RuntimeFlagRef)
      "benchmark_flags" -> resolved(BenchmarkFlagRef.serializer(), BenchmarkFlagRef::resolve, ::BenchmarkFlagRef)
      "benchmark" -> through(BenchmarkDefinition.serializer())
      // As a submission writes it: the untagged fields beside the kind.
      "benchmark_params" -> { json -> TaggedParams.declared(TaggedParams.read(json)).toString() }
      "client_run_spec" -> claimed()
      else -> throw UnknownSection(file)
    }

  /**
   * [roundTrip], for a section this client reads. It only writes `benchmark_params` and `device`, so which of their fields a reader requires is not
   * this client's to say.
   */
  fun decoded(file: String): ((String) -> String)? =
    when (file.substringBefore('/')) {
      "benchmark_params",
      "device" -> null
      else -> roundTrip(file)
    }

  /** Read with [serializer] through [decodePlan] and written back with [PlanJson], as the app reads and writes it. */
  private fun <T> through(serializer: KSerializer<T>): (String) -> String = { json ->
    PlanJson.encodeToString(serializer, decodePlan(serializer, json))
  }

  /** As [through], with the flat ref read through `resolve` into its typed flags and written as the ref `flatten` builds from them. */
  private fun <Ref, Flags> resolved(serializer: KSerializer<Ref>, resolve: (Ref) -> Flags, flatten: (Flags) -> Ref): (String) -> String = { json ->
    PlanJson.encodeToString(serializer, flatten(resolve(decodePlan(serializer, json))))
  }

  /**
   * A spec as a claim reads it: each flag group resolved to its typed flags and flattened back, as the crate's `ClientRunSpec` resolves them at
   * decode, so a knob routed to the wrong field fails here as it would on a run; and validated against its own runtime and model, as a claim runs the
   * crate's `ClientRunSpec::validate` after decoding. The crate's fixture check decodes alone, so this is the stricter of the two: a spec the crate
   * re-encodes but would not validate is refused here.
   */
  private fun claimed(): (String) -> String = { json ->
    val spec = decodePlan(ClientRunSpec.serializer(), json).also(ClientRunSpec::validate)
    val resolved =
      spec.copy(
        runtimeFlags = spec.runtimeFlags?.let { RuntimeFlagRef(it.resolve()) },
        modelFlags = spec.modelFlags?.let { ModelFlagRef(it.resolve()) },
        benchmarkFlags = spec.benchmarkFlags?.let { BenchmarkFlagRef(it.resolve()) },
      )
    PlanJson.encodeToString(ClientRunSpec.serializer(), resolved)
  }

  /** The params a submission declares for the benchmark in `json`, with `benchmark_type` beside them, as `params.json` records them. */
  fun declaredParams(json: String): JsonElement = TaggedParams.declared(BenchmarkParams.from(decodePlan(BenchmarkDefinition.serializer(), json)))

  /** What each of `ids` draws under for the eval benchmark in `json`, as `sampling.json` records it. */
  fun sampling(json: String, ids: Set<String>): Map<String, JsonElement> {
    val definition = decodePlan(BenchmarkDefinition.serializer(), json)
    val sampling = Sampling.fromBenchmark(definition as? EvalBenchmark ?: throw IllegalArgumentException("${definition.benchmarkId} is no eval"))
    // The temperature always, and a cut or a seed only when the entry pins one, as the crate's engines write them into a request.
    return ids.associateWith { id ->
      val drawn = mutableMapOf<String, JsonElement>("temperature" to JsonPrimitive(sampling.temperature.value))
      sampling.topP?.let { drawn["top_p"] = JsonPrimitive(it.value) }
      sampling.topK?.let { drawn["top_k"] = JsonPrimitive(it.value) }
      sampling.minP?.let { drawn["min_p"] = JsonPrimitive(it.value) }
      sampling.seedFor(id)?.let { drawn["seed"] = JsonPrimitive(it) }
      JsonObject(drawn)
    }
  }

  /**
   * The wire variants each mirrored crate enum has here, by the crate's enum name: what the Kotlin type accepts, read from its serializer where one
   * is generated and from its own dispatch table where it is hand-written, so this lists nothing a reader does not accept. The Android counterpart of
   * `ios/gen-contract-variants.py`'s exhaustive switches.
   */
  fun mirroredVariants(): Map<String, Set<String>> =
    mapOf(
      "BenchmarkDefinition" to variantsOf(BenchmarkDefinition.serializer()),
      "BenchmarkEvalCompletionStopReason" to variantsOf(BenchmarkEvalCompletionStopReason.serializer()),
      "BenchmarkFlags" to BenchmarkFlags.APK_VARIANTS.keys.map(::axesName).toSet(),
      // One kind per benchmark type: `TaggedParams.read` is exhaustive over [BenchmarkType], and `BenchmarkParams.from` over the definitions.
      "BenchmarkParams" to variantsOf(BenchmarkType.serializer()),
      "ChatRole" to variantsOf(ChatRole.serializer()),
      "CorpusFormat" to variantsOf(CorpusFormat.serializer()),
      "DatasetAdapter" to variantsOf(DatasetAdapter.serializer()),
      "DatasetUpstream" to variantsOf(DatasetUpstream.serializer()),
      "DeviceFormFactor" to variantsOf(DeviceFormFactor.serializer()),
      "FailureCode" to variantsOf(FailureCode.serializer()),
      "GgufTextSource" to GgufTextSource.TAGS,
      "GgufVisionSource" to GgufVisionSource.TAGS,
      "LlamacppApkPipetteFlavor" to variantsOf(LlamacppApkPipetteFlavor.serializer()),
      "LlamacppLoadMode" to variantsOf(LlamacppLoadMode.serializer()),
      "Model" to Model.Serializer.TYPES,
      "ModelFlags" to ModelFlagRef.VARIANTS.keys.map { (benchmark, model) -> "${benchmark.wire}_${model.wire}" }.toSet(),
      "ReasoningEffort" to variantsOf(ReasoningEffort.serializer()),
      "Runtime" to variantsOf(Runtime.serializer()),
      "RuntimeFlags" to RuntimeFlags.APK_VARIANTS.keys.map(::axesName).toSet(),
    )

  /**
   * The discriminant enum of each internally tagged crate enum, which must name every variant the crate has, refused ones too, as the crate's
   * `ModelType` and `RuntimeType` do: `ios/gen-contract-variants.py`'s `DISCRIMINANTS`. A flag axis keyed on a refused variant reads through them.
   */
  fun discriminants(): Map<String, Set<String>> =
    mapOf("Model" to variantsOf(ModelType.serializer()), "Runtime" to variantsOf(RuntimeType.serializer()))

  /** The crate's name for a flags variant keyed on `axes`: `<benchmark>_<runtime>_<model>`. */
  private fun axesName(axes: FlagAxes): String = "${axes.benchmark.wire}_${axes.runtime.wire}_${axes.model.wire}"

  /**
   * The knobs each flags section's ref declares, by section: its fields but the axes, as `knobs.json` records the keys the crate's ref accepts for
   * each example. A knob the crate adds to an apk variant is then a miss here, not a claim this client refuses at decode.
   */
  fun declaredKnobs(): Map<String, Set<String>> =
    mapOf(
      "runtime_flags" to RuntimeFlagRef.serializer().descriptor.elementNames.toSet() - FLAG_AXES,
      "model_flags" to ModelFlagRef.serializer().descriptor.elementNames.toSet() - FLAG_AXES,
      "benchmark_flags" to BenchmarkFlagRef.serializer().descriptor.elementNames.toSet() - FLAG_AXES,
    )

  private val FLAG_AXES = setOf("benchmark_type", "runtime_type", "model_type")

  /**
   * Why kotlinx refuses `json` as `file`'s section, in its own words: [PlanJson] read directly, so the reason keeps the field path and the value that
   * [decodePlan] cuts. For the test's report alone, which is safe only because a fixture holds no secret; null when kotlinx reads it, as when the
   * refusal is a rule this mirror runs after decoding.
   */
  fun rawRefusal(file: String, json: String): String? {
    val serializer: KSerializer<*> =
      when (file.substringBefore('/')) {
        "runtime" -> Runtime.serializer()
        "device" -> DeviceInfo.serializer()
        "eval_completion" -> BenchmarkEvalCompletion.serializer()
        "failure_code" -> FailureCode.serializer()
        "model" -> Model.serializer()
        "model_flags" -> ModelFlagRef.serializer()
        "runtime_flags" -> RuntimeFlagRef.serializer()
        "benchmark_flags" -> BenchmarkFlagRef.serializer()
        "benchmark" -> BenchmarkDefinition.serializer()
        "client_run_spec" -> ClientRunSpec.serializer()
        else -> return null
      }
    return try {
      PlanJson.decodeFromString(serializer, json)
      null
    } catch (error: IllegalArgumentException) {
      error.message
    }
  }

  /** The variant names a generated serializer spells: an enum's entries, or a sealed type's subclass serial names. */
  private fun variantsOf(serializer: KSerializer<*>): Set<String> {
    val descriptor = serializer.descriptor
    return when (descriptor.kind) {
      SerialKind.ENUM -> descriptor.elementNames.toSet()
      PolymorphicKind.SEALED -> descriptor.getElementDescriptor(1).elementNames.toSet()
      else -> error("${descriptor.serialName} is neither an enum nor a sealed type: give its variants from its own dispatch table")
    }
  }
}

/** An example in a section this test has no reader for: a section the crate added. */
class UnknownSection(file: String) : Exception("$file is in a section this test does not decode")
