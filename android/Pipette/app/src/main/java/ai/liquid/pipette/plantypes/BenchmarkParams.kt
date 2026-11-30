package ai.liquid.pipette.plantypes

import kotlinx.serialization.KSerializer
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.SerializationException
import kotlinx.serialization.descriptors.SerialDescriptor
import kotlinx.serialization.descriptors.buildClassSerialDescriptor
import kotlinx.serialization.encoding.Decoder
import kotlinx.serialization.encoding.Encoder

// The parameters a benchmark is identified by, without its id: pipette-mgmt's `crates/pipette-plan-types/src/benchmark/params.rs`,
// mirrored as iOS mirrors it in `ios/Pipette/Pipette/PlanTypes/Benchmark/Params.swift`.

/**
 * Every `parameter_*` field of a definition, without the prefix: the crate's `BenchmarkParams`. The id and a corpus `dataset` stay on
 * [BenchmarkDefinition]. A submission declares these beside the id, and the server refuses a pair that does not match its catalog, so it never files
 * a run against a stale or edited definition under the id.
 *
 * An eval's temperature is the one it runs at: the entry's, else the eval id's rule. Its other sampling knobs are null when unpinned, left to the
 * client. Each count has its definition's type, so a prompt may be empty (a decode from no prompt, an image-only VL prompt).
 *
 * Written untagged through [Serializer], the crate's `declared_benchmark_params` wire form: the tag rides as the submission's own `benchmark_type`.
 * It is the type's own serializer, so a `BenchmarkParams?` property of a submission writes the same form. This client only writes the pair, so there
 * is no reader here; the contract test keeps a tagged one.
 */
@Serializable(with = BenchmarkParams.Serializer::class)
sealed interface BenchmarkParams {
  val benchmarkType: BenchmarkType

  @Serializable
  data class PrefillThroughput(
    @SerialName("prefill_tokens") val prefillTokens: NonNegativeCount,
    @SerialName("batch_size") val batchSize: BatchSize,
  ) : BenchmarkParams {
    override val benchmarkType: BenchmarkType
      get() = BenchmarkType.PREFILL_THROUGHPUT
  }

  @Serializable
  data class DecodeThroughput(
    @SerialName("prefill_tokens") val prefillTokens: NonNegativeCount,
    @SerialName("decode_tokens") val decodeTokens: PositiveCount,
    @SerialName("batch_size") val batchSize: BatchSize,
  ) : BenchmarkParams {
    override val benchmarkType: BenchmarkType
      get() = BenchmarkType.DECODE_THROUGHPUT
  }

  @Serializable
  data class EndToEndLatency(
    @SerialName("prefill_tokens") val prefillTokens: NonNegativeCount,
    @SerialName("decode_tokens") val decodeTokens: PositiveCount,
    @SerialName("batch_size") val batchSize: BatchSize,
  ) : BenchmarkParams {
    override val benchmarkType: BenchmarkType
      get() = BenchmarkType.END_TO_END_LATENCY
  }

  @Serializable
  data class MaxMemoryUsage(@SerialName("prefill_tokens") val prefillTokens: NonNegativeCount) : BenchmarkParams {
    override val benchmarkType: BenchmarkType
      get() = BenchmarkType.MAX_MEMORY_USAGE
  }

  /** The optional fields are left out when unset, as the crate's `skip_serializing_if` leaves them; the temperature is always resolved. */
  @Serializable
  data class Eval(
    @SerialName("eval_id") val evalId: EvalId,
    @SerialName("dataset_name") val datasetName: String,
    @SerialName("max_tokens") val maxTokens: PositiveCount,
    @SerialName("max_context") val maxContext: PositiveCount? = null,
    @SerialName("mcq_choices") val mcqChoices: List<String>? = null,
    val temperature: SamplingTemperature,
    @SerialName("top_p") val topP: TopP? = null,
    @SerialName("top_k") val topK: TopK? = null,
    @SerialName("min_p") val minP: MinP? = null,
    val seed: SamplingSeed? = null,
  ) : BenchmarkParams {
    override val benchmarkType: BenchmarkType
      get() = BenchmarkType.EVAL
  }

  /**
   * A `vlm_eval`'s params: every sampling knob, temperature included, is null when unpinned, so an entry that pins none keeps the params it had
   * before the knobs existed.
   */
  @Serializable
  data class VlmEval(
    @SerialName("lmms_task") val lmmsTask: String,
    @SerialName("dataset_version") val datasetVersion: String,
    @SerialName("sample_count") val sampleCount: PositiveCount,
    @SerialName("max_tokens") val maxTokens: PositiveCount,
    val temperature: SamplingTemperature? = null,
    @SerialName("top_p") val topP: TopP? = null,
    @SerialName("top_k") val topK: TopK? = null,
    @SerialName("min_p") val minP: MinP? = null,
    @SerialName("presence_penalty") val presencePenalty: PresencePenalty? = null,
    @SerialName("repeat_penalty") val repeatPenalty: RepeatPenalty? = null,
    val seed: SamplingSeed? = null,
    @SerialName("seed_rule") val seedRule: SeedRule? = null,
    @SerialName("prompt_profile") val promptProfile: String? = null,
    @SerialName("image_tokens") val imageTokens: PositiveCount? = null,
  ) : BenchmarkParams {
    override val benchmarkType: BenchmarkType
      get() = BenchmarkType.VLM_EVAL
  }

  @Serializable
  data class VlThroughput(
    @SerialName("image_width") val imageWidth: PositiveCount,
    @SerialName("image_height") val imageHeight: PositiveCount,
    @SerialName("text_tokens") val textTokens: NonNegativeCount,
    @SerialName("decode_tokens") val decodeTokens: PositiveCount,
    @SerialName("num_images") val numImages: NonNegativeCount,
  ) : BenchmarkParams {
    override val benchmarkType: BenchmarkType
      get() = BenchmarkType.VL_THROUGHPUT
  }

  @Serializable
  data class VlMaxMemory(
    @SerialName("image_width") val imageWidth: PositiveCount,
    @SerialName("image_height") val imageHeight: PositiveCount,
    @SerialName("text_tokens") val textTokens: NonNegativeCount,
    @SerialName("decode_tokens") val decodeTokens: PositiveCount? = null,
    @SerialName("num_images") val numImages: NonNegativeCount,
  ) : BenchmarkParams {
    override val benchmarkType: BenchmarkType
      get() = BenchmarkType.VL_MAX_MEMORY
  }

  @Serializable
  data class VlSpecDecode(
    @SerialName("draft_length") val draftLength: PositiveCount,
    @SerialName("max_tokens") val maxTokens: PositiveCount,
    @SerialName("batch_size") val batchSize: BatchSize,
    val temperature: SamplingTemperature,
  ) : BenchmarkParams {
    override val benchmarkType: BenchmarkType
      get() = BenchmarkType.VL_SPEC_DECODE
  }

  companion object {
    /** The crate's `From<&BenchmarkDefinition>`. */
    fun from(definition: BenchmarkDefinition): BenchmarkParams =
      when (definition) {
        is PrefillThroughputBenchmark -> PrefillThroughput(definition.parameterPrefillTokens, definition.parameterBatchSize)
        is DecodeThroughputBenchmark ->
          DecodeThroughput(definition.parameterPrefillTokens, definition.parameterDecodeTokens, definition.parameterBatchSize)
        is EndToEndLatencyBenchmark ->
          EndToEndLatency(definition.parameterPrefillTokens, definition.parameterDecodeTokens, definition.parameterBatchSize)
        is MaxMemoryUsageBenchmark -> MaxMemoryUsage(definition.parameterPrefillTokens)
        is EvalBenchmark ->
          Eval(
            evalId = definition.parameterEvalId,
            datasetName = definition.parameterDatasetName,
            maxTokens = definition.parameterMaxTokens,
            maxContext = definition.parameterMaxContext,
            mcqChoices = definition.parameterMcqChoices,
            // The crate's `unwrap_or_default`: a rule out of range declares greedy rather than failing the pair. Every known rule is in range.
            temperature = definition.parameterTemperature ?: SamplingTemperature.ofOrGreedy(definition.parameterEvalId.samplingTemperature),
            topP = definition.parameterTopP,
            topK = definition.parameterTopK,
            minP = definition.parameterMinP,
            seed = definition.parameterSeed,
          )
        is VlmEvalBenchmark ->
          VlmEval(
            lmmsTask = definition.parameterLmmsTask,
            datasetVersion = definition.parameterDatasetVersion,
            sampleCount = definition.parameterSampleCount,
            maxTokens = definition.parameterMaxTokens,
            temperature = definition.parameterTemperature,
            topP = definition.parameterTopP,
            topK = definition.parameterTopK,
            minP = definition.parameterMinP,
            presencePenalty = definition.parameterPresencePenalty,
            repeatPenalty = definition.parameterRepeatPenalty,
            seed = definition.parameterSeed,
            seedRule = definition.parameterSeedRule,
            promptProfile = definition.parameterPromptProfile,
            imageTokens = definition.parameterImageTokens,
          )
        is VlThroughputBenchmark ->
          VlThroughput(
            definition.parameterImageWidth,
            definition.parameterImageHeight,
            definition.parameterTextTokens,
            definition.parameterDecodeTokens,
            definition.parameterNumImages,
          )
        is VlMaxMemoryBenchmark ->
          VlMaxMemory(
            definition.parameterImageWidth,
            definition.parameterImageHeight,
            definition.parameterTextTokens,
            definition.parameterDecodeTokens,
            definition.parameterNumImages,
          )
        is VlSpecDecodeBenchmark ->
          VlSpecDecode(definition.parameterDraftLength, definition.parameterMaxTokens, definition.parameterBatchSize, definition.parameterTemperature)
      }
  }

  /**
   * The untagged object a submission writes: each kind's fields alone, with no `benchmark_type` beside them, as the crate's wire form has it. Write
   * only: the untagged form does not say which kind it holds, so a read is refused.
   */
  object Serializer : KSerializer<BenchmarkParams> {
    override val descriptor: SerialDescriptor = buildClassSerialDescriptor("ai.liquid.pipette.plantypes.BenchmarkParams")

    override fun deserialize(decoder: Decoder): BenchmarkParams =
      throw SerializationException("benchmark params are written only: the untagged form names no kind to read")

    override fun serialize(encoder: Encoder, value: BenchmarkParams) =
      when (value) {
        is PrefillThroughput -> encoder.encodeSerializableValue(PrefillThroughput.serializer(), value)
        is DecodeThroughput -> encoder.encodeSerializableValue(DecodeThroughput.serializer(), value)
        is EndToEndLatency -> encoder.encodeSerializableValue(EndToEndLatency.serializer(), value)
        is MaxMemoryUsage -> encoder.encodeSerializableValue(MaxMemoryUsage.serializer(), value)
        is Eval -> encoder.encodeSerializableValue(Eval.serializer(), value)
        is VlmEval -> encoder.encodeSerializableValue(VlmEval.serializer(), value)
        is VlThroughput -> encoder.encodeSerializableValue(VlThroughput.serializer(), value)
        is VlMaxMemory -> encoder.encodeSerializableValue(VlMaxMemory.serializer(), value)
        is VlSpecDecode -> encoder.encodeSerializableValue(VlSpecDecode.serializer(), value)
      }
  }
}
