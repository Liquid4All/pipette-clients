package ai.liquid.pipette.plantypes

import kotlinx.serialization.KSerializer
import kotlinx.serialization.Serializable
import kotlinx.serialization.SerializationException
import kotlinx.serialization.encoding.AbstractEncoder
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.modules.EmptySerializersModule
import kotlinx.serialization.modules.SerializersModule
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * The hand-written benchmark logic no contract fixture reaches: `BenchmarkTypeTests.swift`, `EvalIdTests.swift` and the sampling and corpus rules of
 * `benchmark/mod.rs`, `eval_id.rs`, `sampling.rs` and `dataset.rs`, each held to the crate's own cases.
 */
class BenchmarkTest {
  private companion object {
    /** `i64::MAX`, spelled out: the compiler cannot fold `Long.MAX_VALUE.toULong()`. */
    const val I64_MAX: ULong = 9_223_372_036_854_775_807uL
  }

  /** The crate's variant list in the crate's order: a type missing here is a spelling that fails to decode on this side alone. */
  @Test
  fun benchmarkTypeDeclaresTheCratesVariantsInItsOrder() {
    assertEquals(
      listOf(
        "prefill_throughput",
        "decode_throughput",
        "end_to_end_latency",
        "max_memory_usage",
        "eval",
        "vlm_eval",
        "vl_throughput",
        "vl_max_memory",
        "vl_spec_decode",
      ),
      BenchmarkType.entries.map { it.wire },
    )
  }

  /** `from_str_round_trips_every_variant` and `from_str_accepts_snake_and_kebab`; an unknown spelling is refused, quoted escaped. */
  @Test
  fun parsingTakesEitherSpellingAndRefusesAnUnknownOneEscaped() {
    for (type in BenchmarkType.entries) assertEquals(type, BenchmarkType.parse(type.wire))
    assertEquals(BenchmarkType.PREFILL_THROUGHPUT, BenchmarkType.parse("prefill-throughput"))
    val error = assertThrows(UnknownBenchmarkType::class.java) { BenchmarkType.parse("mystery\nFORGED") }
    assertEquals("unknown benchmark type \"mystery\\nFORGED\"", error.message)
  }

  /** `from_id_maps_every_benchmark_family`: `vl_max_memory` is not swallowed by `vl_throughput`, and a catalog side is stripped first. */
  @Test
  fun fromIdMapsEveryFamilyAndToleratesAnUnknownOne() {
    val cases =
      mapOf(
        "prefill_throughput_256" to BenchmarkType.PREFILL_THROUGHPUT,
        "decode_throughput_512_100" to BenchmarkType.DECODE_THROUGHPUT,
        "end_to_end_latency_8192_256" to BenchmarkType.END_TO_END_LATENCY,
        "max_memory_usage_4096" to BenchmarkType.MAX_MEMORY_USAGE,
        "eval_ifbench_2026.06.1" to BenchmarkType.EVAL,
        "remote/eval_mmlu" to BenchmarkType.EVAL,
        "eval" to BenchmarkType.EVAL,
        "vlm_eval_mmstar_2026.07.1" to BenchmarkType.VLM_EVAL,
        "vlm_eval" to BenchmarkType.VLM_EVAL,
        "vl_max_memory_256x256_text0_img1" to BenchmarkType.VL_MAX_MEMORY,
        "vl_throughput_512x512_text0_decode64_img1" to BenchmarkType.VL_THROUGHPUT,
        "local/vl_max_memory_512x512_text1024_img1" to BenchmarkType.VL_MAX_MEMORY,
        "vl_spec_decode_mmspec_test_gqa_k8" to BenchmarkType.VL_SPEC_DECODE,
        "remote/vl_spec_decode_mmspec_test_gqa_k8" to BenchmarkType.VL_SPEC_DECODE,
      )
    for ((id, type) in cases) assertEquals(id, type, BenchmarkType.fromId(id))
    for (id in listOf("bogus_id", "mystery_metric_1", "evaluation", "other/eval_x")) assertNull(id, BenchmarkType.fromId(id))
  }

  /** The crate's `check_benchmark_id`: ASCII alphanumeric first, then `_`, `.` or `-`; never a catalog side or a Unicode digit. */
  @Test
  fun aBenchmarkIdIsHeldToTheServersGrammar() {
    for (id in listOf("a", "eval_ifbench_2026.06.1", "Z-9")) assertTrue(id, BenchmarkId.validate(id))
    for (id in listOf("", "_a", "-a", ".a", "remote/eval", "a b", "a\u0661", "\u0661")) assertTrue(id, !BenchmarkId.validate(id))
    assertThrows(ModelError.InvalidBenchmarkId::class.java) { BenchmarkId.of("local/x") }
  }

  @Test
  fun aBatchIsTheTimingKindsAloneAndEvalAloneSamples() {
    val id = BenchmarkId.of("b")
    val batch = BatchSize.of(4)
    assertEquals(batch, PrefillThroughputBenchmark(id, NonNegativeCount.ZERO, batch).batchSize)
    assertEquals(batch, DecodeThroughputBenchmark(id, NonNegativeCount.ZERO, PositiveCount.of(1), batch).batchSize)
    assertEquals(batch, EndToEndLatencyBenchmark(id, NonNegativeCount.ZERO, PositiveCount.of(1), batch).batchSize)
    assertNull(MaxMemoryUsageBenchmark(id, NonNegativeCount.ZERO).batchSize)
    assertNull(eval("ifbench").batchSize)
    val greedy = MaxMemoryUsageBenchmark(id, NonNegativeCount.ZERO).evalTemperature()
    assertEquals(SamplingTemperature.GREEDY, greedy)
    assertEquals(0.6, eval("ifbench").evalTemperature().value, 0.0)
    assertEquals(0.0, eval("mmlu_pro").evalTemperature().value, 0.0)
    assertEquals(1.5, eval("ifbench", temperature = SamplingTemperature.of(1.5)).evalTemperature().value, 0.0)
  }

  /** A batch is refused at zero and past `Int32.max`, never truncated. */
  @Test
  fun aBatchIsRefusedOutsideItsRange() {
    assertThrows(ModelError.OutOfRange::class.java) { BatchSize.of(0) }
    assertThrows(ModelError.OutOfRange::class.java) { BatchSize.of(Int.MAX_VALUE + 1L) }
    assertEquals(Int.MAX_VALUE, decodePlan(BatchSize.Serializer, "2147483647").value)
    assertEquals("2", PlanJson.encodeToString(BatchSize.Serializer, BatchSize.of(2)))
  }

  /** The crate's `positive_zero`, ported from `negativeZeroReadsAsZero`: a `-0.0` is stored, and so written, as `0.0`, by construction and decode. */
  @Test
  fun aNegativeZeroKnobIsStoredAsPositiveZero() {
    val knobs: List<Pair<(Double) -> Double, KSerializer<*>>> =
      listOf(
        { value: Double -> SamplingTemperature.of(value).value } to SamplingTemperature.Serializer,
        { value: Double -> TopP.of(value).value } to TopP.Serializer,
        { value: Double -> MinP.of(value).value } to MinP.Serializer,
        { value: Double -> PresencePenalty.of(value).value } to PresencePenalty.Serializer,
      )
    for ((construct, serializer) in knobs) {
      assertEquals(0.0.toBits(), construct(-0.0).toBits())
      for (body in listOf("-0.0", "-0")) {
        @Suppress("UNCHECKED_CAST") val decoded = decodePlan(serializer as KSerializer<Any>, body)
        assertEquals("0.0", PlanJson.encodeToString(serializer, decoded))
      }
    }
  }

  /** Every knob refuses a value outside its range, `NaN` included, as the crate's `finite` does. */
  @Test
  fun aKnobIsRefusedOutsideItsRange() {
    for (value in listOf(-0.1, 2.1, Double.NaN)) assertThrows(ModelError.OutOfRange::class.java) { SamplingTemperature.of(value) }
    for (value in listOf(-0.1, 1.1, Double.NaN)) assertThrows(ModelError.OutOfRange::class.java) { TopP.of(value) }
    for (value in listOf(-0.1, 1.1, Double.NaN)) assertThrows(ModelError.OutOfRange::class.java) { MinP.of(value) }
    for (value in listOf(-2.1, 2.1, Double.NaN)) assertThrows(ModelError.OutOfRange::class.java) { PresencePenalty.of(value) }
    assertEquals(-2.0, PresencePenalty.of(-2.0).value, 0.0)
    assertEquals(2.0, PresencePenalty.of(2.0).value, 0.0)
    for (value in listOf(-0.0, 0.0, 2.1, Double.NaN)) assertThrows(ModelError.OutOfRange::class.java) { RepeatPenalty.of(value) }
    assertEquals(0.05, RepeatPenalty.of(0.05).value, 0.0)
    assertEquals(2.0, RepeatPenalty.of(2.0).value, 0.0)
    assertThrows(ModelError.OutOfRange::class.java) { PositiveSeconds.of(0uL) }
    assertEquals(1uL, PositiveSeconds.of(1uL).value)
    assertThrows(ModelError.OutOfRange::class.java) { SamplingSeed.of(U32_MAX + 1) }
    assertThrows(ModelError.OutOfRange::class.java) { TopK.of(-1) }
    assertEquals(U32_MAX, SamplingSeed.of(U32_MAX).value)
  }

  /** A knob is written to JSON alone, as it is read from JSON alone. */
  @Test
  fun aKnobRefusesAnEncoderThatIsNotJson() {
    val values: List<Pair<KSerializer<*>, Any>> =
      listOf(
        SamplingTemperature.Serializer to SamplingTemperature.of(0.5),
        TopP.Serializer to TopP.of(0.5),
        MinP.Serializer to MinP.of(0.5),
        PresencePenalty.Serializer to PresencePenalty.of(0.5),
        RepeatPenalty.Serializer to RepeatPenalty.of(1.1),
        TopK.Serializer to TopK.of(40),
        SamplingSeed.Serializer to SamplingSeed.of(7),
        BatchSize.Serializer to BatchSize.of(2),
      )
    for ((serializer, value) in values) {
      @Suppress("UNCHECKED_CAST") assertThrows(SerializationException::class.java) { (serializer as KSerializer<Any>).serialize(NotJson, value) }
    }
  }

  /**
   * The crate's `sample_seed`: a repeat offsets the base seed and wraps at `u32::MAX`; a bare id or a suffix that is no `u32` draws the base seed.
   */
  @Test
  fun aSampleDrawsTheBaseSeedOffsetByItsRepeat() {
    val sampling = Sampling.fromBenchmark(eval("ifbench", seed = SamplingSeed.of(U32_MAX)))
    assertEquals(U32_MAX, sampling.seedFor("row"))
    assertEquals(0L, sampling.seedFor("row#1"))
    for (suffix in listOf("draft", "-5", "4294967296", "\u0661")) assertEquals(suffix, U32_MAX, sampling.seedFor("row#$suffix"))
    assertNull(Sampling.fromBenchmark(eval("ifbench")).seedFor("row#1"))
  }

  /**
   * The crate's `a_per_sample_entry_seeds_each_sample_by_hash` and `an_entry_without_a_seed_rule_keeps_the_repeat_offset`: a `vlm_eval` entry on
   * [SeedRule.PER_SAMPLE_SHA256] derives each sample's seed from the first four bytes of `sha256("<seed>|<sample_id>")` in UTF-8, big-endian, while
   * an entry that names no rule keeps the repeat offset, and [BenchmarkParams.from] declares `seed_rule` when pinned.
   */
  @Test
  fun aVlmEvalSampleSeedFollowsItsEntrysSeedRule() {
    val cases =
      listOf(
        Triple(0L, "row-3", 1_612_673_859L),
        Triple(0L, "row-3#0", 938_398_776L),
        Triple(0L, "row-3#1", 1_708_530_419L),
        Triple(7L, "row-3#0", 892_101_227L),
        Triple(7L, "row-3#2", 3_501_035_444L),
        Triple(U32_MAX, "row-1#1", 1_422_242_358L),
        Triple(0L, "élément-3#1", 1_252_465_368L),
        Triple(7L, "图像-2", 225_674_150L),
      )
    for ((seed, sampleId, expected) in cases) {
      val entry = vlmEval(seed = SamplingSeed.of(seed), seedRule = SeedRule.PER_SAMPLE_SHA256)
      assertEquals("$seed|$sampleId", expected, entry.sampleSeed(sampleId))
      assertEquals(SeedRule.PER_SAMPLE_SHA256, (BenchmarkParams.from(entry) as BenchmarkParams.VlmEval).seedRule)
    }
    val repeatOffset = vlmEval(seed = SamplingSeed.of(7))
    assertEquals(7L, repeatOffset.sampleSeed("row-3"))
    assertEquals(7L, repeatOffset.sampleSeed("row-3#0"))
    assertEquals(9L, repeatOffset.sampleSeed("row-3#2"))
    assertNull((BenchmarkParams.from(repeatOffset) as BenchmarkParams.VlmEval).seedRule)
    assertNull(vlmEval().sampleSeed("row-3"))
  }

  /** `knownEvalIdSpellingMatchesScoringBackend` and `knownEvalIdRoundTripsEveryVariant`: `math_500` is spelled out, not derived. */
  @Test
  fun aKnownEvalIdIsSpelledAsTheScoringBackendSpellsIt() {
    assertEquals(listOf("ifbench", "ifstruct", "gpqa_diamond", "math_500"), KnownEvalId.entries.map { it.wire })
    for (known in KnownEvalId.entries) assertEquals(EvalId.Known(known), EvalId.of(known.wire))
    for (raw in listOf("mmlu_pro", "totally_unknown_eval", "MATH_500")) assertEquals(EvalId.Unknown(raw), EvalId.of(raw))
  }

  /** `eval_id_round_trips_through_string_losslessly`, through a container, since an id is always a field on the wire. */
  @Test
  fun anEvalIdRoundTripsThroughAStringLosslessly() {
    for (id in listOf(EvalId.Known(KnownEvalId.MATH_500), EvalId.Unknown("some_future_eval"))) {
      val json = PlanJson.encodeToString(EvalIdHolder.serializer(), EvalIdHolder(id))
      assertEquals("""{"eval_id":"${id.wire}"}""", json)
      assertEquals(id, decodePlan(EvalIdHolder.serializer(), json).evalId)
    }
  }

  /** `eval_id_unknown_is_greedy` and `every_eval_id_rule_is_a_valid_temperature`. */
  @Test
  fun everyEvalRuleIsAValidTemperatureAndAnUnknownEvalIsGreedy() {
    for (known in KnownEvalId.entries) assertEquals(known.samplingTemperature, SamplingTemperature.of(known.samplingTemperature).value, 0.0)
    assertEquals(0.0, EvalId.Unknown("anything").samplingTemperature, 0.0)
    assertEquals(0.6, EvalId.Known(KnownEvalId.IFBENCH).samplingTemperature, 0.0)
  }

  /** The params temperature is the crate's `unwrap_or_default`: the pin, else the rule, and greedy for a rule out of range. */
  @Test
  fun theParamsTemperatureFallsBackToGreedyForARuleOutOfRange() {
    for (value in listOf(2.5, -1.0, Double.NaN)) assertEquals(SamplingTemperature.GREEDY, SamplingTemperature.ofOrGreedy(value))
    assertEquals(0.6, SamplingTemperature.ofOrGreedy(0.6).value, 0.0)
    assertEquals(0.6, (BenchmarkParams.from(eval("ifbench")) as BenchmarkParams.Eval).temperature.value, 0.0)
    assertEquals(
      1.0,
      (BenchmarkParams.from(eval("ifbench", temperature = SamplingTemperature.of(1.0))) as BenchmarkParams.Eval).temperature.value,
      0.0,
    )
  }

  /** `BenchmarkParams` is its own serializer's type, so a property of it writes the untagged form rather than throwing. */
  @Test
  fun aParamsPropertyWritesTheUntaggedForm() {
    val params = BenchmarkParams.from(MaxMemoryUsageBenchmark(BenchmarkId.of("m"), NonNegativeCount.of(64)))
    assertEquals("""{"params":{"prefill_tokens":64}}""", PlanJson.encodeToString(ParamsHolder.serializer(), ParamsHolder(params)))
    assertEquals("{}", PlanJson.encodeToString(ParamsHolder.serializer(), ParamsHolder(null)))
  }

  /** `a_repository_url_normalizes_its_scheme_away` and `an_unusable_repository_url_is_rejected`, plus the leading characters the crate refuses. */
  @Test
  fun aDatasetRepositoryUrlIsSanitizedThenHeldToHostPath() {
    for (raw in
      listOf("https://github.com/acme/corpus", "http://github.com/acme/corpus", "github.com/acme/corpus", " https://github.com/acme/corpus\n")) {
      assertEquals(raw, "github.com/acme/corpus", DatasetRepositoryUrl.of(raw).value)
    }
    for (raw in
      listOf(
        "ssh://github.com/acme/corpus",
        "/acme/corpus",
        "acme",
        "github.com/acme corpus",
        ".a/b",
        "-a/b",
        "",
        "https://",
        "gitlab.com/acme/corpus",
        "github.com/",
        "127.0.0.1/acme/corpus",
        "user:pass@github.com/acme/corpus",
        "github.com:8443/acme/corpus",
      )) {
      assertThrows(raw, ModelError.InvalidRepositoryUrl::class.java) { DatasetRepositoryUrl.of(raw) }
    }
  }

  /** `an_escaping_subpath_is_rejected` and `a_moving_revision_is_not_a_pin`, with a git id's case and length. */
  @Test
  fun aDatasetPathCannotEscapeAndAGitOidIsAFullLowercaseSha() {
    for (raw in listOf("/absolute", "../escape", "dataset/../escape", "", "a/./b", "a//b", "a b")) {
      assertThrows(raw, ModelError.InvalidDatasetPath::class.java) { DatasetPath.of(raw) }
    }
    assertEquals("images/GQA", DatasetPath.of(" images/GQA ").value)
    val sha = "0123456789abcdef0123456789abcdef01234567"
    assertEquals(sha, GitOid.of(sha).value)
    for (raw in listOf("main", "v1.0", "2904868", sha.uppercase(), sha.dropLast(1), sha + "8")) {
      assertThrows(raw, ModelError.InvalidGitOid::class.java) { GitOid.of(raw) }
    }
  }

  /** The crate's `Git` case has no untagged form, so encoded on its own it carries `source` first, as it does as a [DatasetUpstream]. */
  @Test
  fun aGitUpstreamWritesItsTagHoweverItIsReached() {
    val sha = "0123456789abcdef0123456789abcdef01234567"
    val git = DatasetUpstream.Git(DatasetRepositoryUrl.of("github.com/a/b"), GitOid.of(sha), null, GitOid.of(sha), Sha256.of("a".repeat(64)))
    val direct = PlanJson.encodeToJsonElement(DatasetUpstream.Git.serializer(), git).jsonObject
    assertEquals(PlanJson.encodeToJsonElement(DatasetUpstream.serializer(), git), direct)
    assertEquals("source", direct.keys.first())
    assertEquals(JsonPrimitive("git"), direct["source"])
    assertEquals(git, decodePlan(DatasetUpstream.serializer(), direct))
    assertEquals(git, decodePlan(DatasetUpstream.Git.serializer(), direct))
    assertThrows(SerializationException::class.java) { decodePlan(DatasetUpstream.Git.serializer(), JsonObject(direct - "source")) }
    val missing = assertThrows(SerializationException::class.java) { decodePlan(DatasetUpstream.serializer(), JsonObject(direct - "source")) }
    assertEquals("missing field: the tag of a tagged type is absent or null", missing.message)
  }

  /** A crate struct variant has a tag on its own too: a [LlamacppApkPipette] writes `type` first, and reads back as a [Runtime] or on its own. */
  @Test
  fun anApkRuntimeWritesItsTagHoweverItIsReached() {
    val runtime =
      LlamacppApkPipette(SourceRepository(RepositoryUrl.of("github.com/a/b"), NonEmptyString.of("b1")), LlamacppApkPipetteFlavor.ANDROID_ARM64_V8)
    val direct = PlanJson.encodeToString(LlamacppApkPipette.serializer(), runtime)
    assertEquals(
      """{"type":"llamacpp_apk_pipette","repository_url":"github.com/a/b","repository_version":"b1","flavor":"android-arm64-v8"}""",
      direct,
    )
    assertEquals(direct, PlanJson.encodeToString(Runtime.serializer(), runtime))
    assertEquals(runtime, decodePlan(Runtime.serializer(), direct))
    assertEquals(runtime, decodePlan(LlamacppApkPipette.serializer(), direct))
    assertThrows(SerializationException::class.java) {
      decodePlan(LlamacppApkPipette.serializer(), """{"repository_url":"github.com/a/b","repository_version":"b1","flavor":"android-arm64-v8"}""")
    }
  }

  /** A missing field names the runtime's tag, never a private class; a `null` enum is serde's `invalid type: null`, not an unknown variant. */
  @Test
  fun aMissingFieldNamesTheTagAndANullEnumIsAnInvalidType() {
    val source = """"repository_url":"github.com/a/b","repository_version":"b1""""
    val refusals =
      mapOf(
        """{"type":"llamacpp_apk_pipette",$source}""" to
          "Field 'flavor' is required for type with serial name 'llamacpp_apk_pipette', but it was missing",
        """{"type":"llamacpp_apk_pipette","repository_version":"b1","flavor":"android-arm64-v8"}""" to
          "Field 'repository_url' is required for type with serial name 'llamacpp_apk_pipette', but it was missing",
        """{"type":"llamacpp_apk_pipette",$source,"flavor":null}""" to "invalid type: null, expected enum LlamacppApkPipetteFlavor",
        """{"type":"mlx_macos_pipette",$source}""" to "`type` is `mlx_macos_pipette`, a runtime the crate knows and this device cannot be",
      )
    for ((body, message) in refusals) {
      assertEquals(body, message, assertThrows(body, SerializationException::class.java) { decodePlan(Runtime.serializer(), body) }.message)
    }
    val nullStop =
      assertThrows(SerializationException::class.java) {
        decodePlan(BenchmarkEvalCompletion.serializer(), """{"id":"r","completion":"","stop_reason":null}""")
      }
    assertEquals("invalid type: null, expected enum BenchmarkEvalCompletionStopReason", nullStop.message)
    assertEquals(
      BenchmarkEvalCompletionStopReason.UNKNOWN,
      decodePlan(BenchmarkEvalCompletion.serializer(), """{"id":"r","completion":""}""").stopReason,
    )
  }

  /** The aliases a source reads under are its `@JsonNames`, read off the descriptor rather than restated beside it. */
  @Test
  fun aSourcesAliasesAreReadOffItsDescriptor() {
    assertEquals(
      mapOf("repository_url" to listOf("source_repo"), "repository_version" to listOf("version")),
      RefuseAliasedTwice(SourceRepository.generatedSerializer()).aliases,
    )
  }

  /**
   * mgmt's upload reads a completion id as a `NonEmptyTrimmedString`, so a blank one cannot be built; a padded one is kept as written. The count
   * keeps the crate's whole `u64`, as a checkpoint row holds it.
   */
  @Test
  fun aBlankCompletionIdCannotBeBuilt() {
    for (id in listOf("", " ", "\t\u3000")) assertThrows(id, ModelError.EmptyValue::class.java) { BenchmarkEvalCompletion(id, "") }
    assertEquals(" r#0 ", decodePlan(BenchmarkEvalCompletion.serializer(), """{"id":" r#0 ","completion":""}""").id)
    refusesAs(ModelError.EmptyValue().message, BenchmarkEvalCompletion.serializer(), """{"id":"  ","completion":""}""")
    assertEquals(ULong.MAX_VALUE, BenchmarkEvalCompletion("r", "", completionTokens = ULong.MAX_VALUE).completionTokens)
  }

  /** mgmt's `GpuVramRequiresGpuModel` and `NpuVramRequiresNpuModel`, and its `ByteCount` width, at construction. */
  @Test
  fun aDeviceMgmtWouldRefuseCannotBeBuilt() {
    val name = NonEmptyTrimmedString.of("n")
    fun device(ram: ULong = 1u, gpu: String? = null, gpuVram: ULong? = null, npu: String? = null, npuVram: ULong? = null) =
      DeviceInfo(
        deviceName = name,
        deviceFormFactor = DeviceFormFactor.PHONE,
        deviceOsName = name,
        deviceOsVersion = name,
        deviceChipModel = name,
        deviceRamBytes = ram,
        deviceGpuModel = gpu?.let(NonEmptyTrimmedString::of),
        deviceGpuVramBytes = gpuVram,
        deviceNpuModel = npu?.let(NonEmptyTrimmedString::of),
        deviceNpuVramBytes = npuVram,
      )
    assertEquals("device_gpu_vram_bytes requires device_gpu_model", assertThrows(VramWithoutModel::class.java) { device(gpuVram = 1u) }.message)
    assertEquals("device_npu_vram_bytes requires device_npu_model", assertThrows(VramWithoutModel::class.java) { device(npuVram = 1u) }.message)
    device(gpu = "g", gpuVram = 1u, npu = "n", npuVram = 1u)
    device(gpu = "g")
    val past = I64_MAX + 1u
    assertThrows(ModelError.OutOfRange::class.java) { device(ram = past) }
    assertThrows(ModelError.OutOfRange::class.java) { device(gpu = "g", gpuVram = past) }
    assertThrows(ModelError.OutOfRange::class.java) { device(npu = "n", npuVram = past) }
    device(ram = I64_MAX)
  }

  private fun refusesAs(message: String?, serializer: KSerializer<*>, body: String) =
    assertEquals(body, message, assertThrows(body, SerializationException::class.java) { decodePlan(serializer, body) }.message)

  private fun eval(evalId: String, temperature: SamplingTemperature? = null, seed: SamplingSeed? = null) =
    EvalBenchmark(
      benchmarkId = BenchmarkId.of("eval_$evalId"),
      parameterEvalId = EvalId.of(evalId),
      parameterDatasetName = "d",
      parameterMaxTokens = PositiveCount.of(256),
      parameterTemperature = temperature,
      parameterSeed = seed,
    )

  private fun vlmEval(seed: SamplingSeed? = null, seedRule: SeedRule? = null) =
    VlmEvalBenchmark(
      benchmarkId = BenchmarkId.of("vlm_eval_mmstar"),
      parameterLmmsTask = "mmstar",
      parameterDatasetVersion = "2026.10.1",
      parameterSampleCount = PositiveCount.of(1500),
      parameterMaxTokens = PositiveCount.of(8192),
      parameterSeed = seed,
      parameterSeedRule = seedRule,
    )

  @Serializable private data class EvalIdHolder(@kotlinx.serialization.SerialName("eval_id") val evalId: EvalId)

  @Serializable private data class ParamsHolder(val params: BenchmarkParams? = null)

  /** An encoder of no particular format, standing for one that is not JSON. */
  private object NotJson : AbstractEncoder() {
    override val serializersModule: SerializersModule = EmptySerializersModule()

    override fun encodeValue(value: Any) = Unit
  }
}
