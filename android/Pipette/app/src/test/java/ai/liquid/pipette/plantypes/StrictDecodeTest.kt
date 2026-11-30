package ai.liquid.pipette.plantypes

import java.io.File
import java.lang.reflect.Modifier
import java.util.jar.JarFile
import kotlinx.serialization.ExperimentalSerializationApi
import kotlinx.serialization.KSerializer
import kotlinx.serialization.SerializationException
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.JsonUnquotedLiteral
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Where the mirror refuses what the crate refuses and no contract fixture reaches: the shapes a hand-written body or a malformed one takes (a quoted
 * number, a blank string, a field spelled under both its names), and what a refusal may say about the body it refused.
 */
class StrictDecodeTest {
  private companion object {
    const val PACKAGE = "ai.liquid.pipette.plantypes"
  }

  @Test
  fun aQuotedNumberIsRefusedWhereTheCrateWantsANumber() {
    refuses(PositiveCount.Serializer, "\"3\"")
    refuses(PositiveSeconds.Serializer, "\"1\"")
    refuses(PositiveSeconds.Serializer, "0")
    refuses(PositiveSeconds.Serializer, "-1")
    refuses(PositiveSeconds.Serializer, "18446744073709551616")
    assertEquals(ULong.MAX_VALUE, decodePlan(PositiveSeconds.Serializer, "18446744073709551615").value)
    refuses(NonNegativeCount.Serializer, "\"0\"")
    refuses(BatchSize.Serializer, "\"2\"")
    refuses(SamplingTemperature.Serializer, "\"0.5\"")
    refuses(PresencePenalty.Serializer, "\"0.5\"")
    refuses(PresencePenalty.Serializer, "-2.1")
    refuses(PresencePenalty.Serializer, "2.1")
    assertEquals(0.5, decodePlan(PresencePenalty.Serializer, "0.5").value, 0.0)
    refuses(RepeatPenalty.Serializer, "\"1.1\"")
    refuses(RepeatPenalty.Serializer, "0.0")
    refuses(RepeatPenalty.Serializer, "2.1")
    assertEquals("1.1", PlanJson.encodeToString(RepeatPenalty.Serializer, decodePlan(RepeatPenalty.Serializer, "1.1")))
    refuses(SamplingSeed.Serializer, "\"7\"")
    refuses(RuntimeFlagRef.serializer(), apkRef(""""ctx_size":"4096""""))
    refuses(ModelFlagRef.serializer(), """{"benchmark_type":"eval","model_type":"gguf_text","enable_thinking":"true"}""")
    refuses(BenchmarkFlagRef.serializer(), apkBenchmarkRef("""{"max_wait_secs":"1800"}"""))
    refuses(BenchmarkFlagRef.serializer(), apkBenchmarkRef("""{"skip_thermal":"true"}"""))
    refuses(BenchmarkEvalCompletion.serializer(), """{"id":"r#0","completion":"","failed":"true"}""")
    refuses(BenchmarkEvalCompletion.serializer(), """{"id":"r#0","completion":"","completion_tokens":"5"}""")
    refuses(RuntimeFlagRef.serializer(), apkRef(""""n_ubatch":"512""""))
    refuses(RuntimeFlagRef.serializer(), apkRef(""""number_gpu_layers":"99""""))
    refuses(BenchmarkDefinition.serializer(), vlSpecDecode().replace(Regex(""""bytes": (\d+)"""), "\"bytes\": \"$1\""))
    val device = """"device_name":"n","device_form_factor":"phone","device_os_name":"Android","device_os_version":"16","device_chip_model":"x""""
    // Each body reads with its counts bare, so the quote is what it is refused for.
    decodePlan(DeviceInfo.serializer(), """{$device,"device_ram_bytes":1}""")
    decodePlan(DeviceInfo.serializer(), """{$device,"device_ram_bytes":1,"device_gpu_model":"g","device_gpu_vram_bytes":2}""")
    refuses(DeviceInfo.serializer(), """{$device,"device_ram_bytes":"1"}""")
    refuses(DeviceInfo.serializer(), """{$device,"device_ram_bytes":1,"device_gpu_model":"g","device_gpu_vram_bytes":"2"}""")
  }

  @Test
  fun aNegativeZeroIsNoIntegerAndACapitalTrueNoBoolean() {
    refuses(RuntimeFlagRef.serializer(), apkRef(""""ctx_size":-0"""))
    refuses(NonNegativeCount.Serializer, "-0")
    refuses(TopK.Serializer, "-0")
    refuses(SamplingSeed.Serializer, "-0")
    // Nor is an exponent spelling, though it names one: serde reads `1e2` as a float.
    refuses(PositiveCount.Serializer, "1e2")
    for (spelling in listOf("TRUE", "True", "fAlSe")) {
      refuses(BenchmarkFlagRef.serializer(), apkBenchmarkRef("""{"skip_thermal":$spelling}"""))
      refuses(BenchmarkEvalCompletion.serializer(), """{"id":"r#0","completion":"","failed":$spelling}""")
    }
  }

  @Test
  fun aRefusalNamesTheKindItGot() {
    val kinds = mapOf("true" to "a boolean", "1.5" to "a non-integer number", "\"5\"" to "a string", "{}" to "an object or array")
    for ((token, kind) in kinds) {
      val error = assertThrows(SerializationException::class.java) { decodePlan(RuntimeFlagRef.serializer(), apkRef(""""ctx_size":$token""")) }
      assertTrue(error.message, error.message.orEmpty().contains("got $kind"))
    }
    val error = assertThrows(SerializationException::class.java) { decodePlan(StrictBoolean, "1") }
    assertTrue(error.message, error.message.orEmpty().contains("got an integer"))
  }

  @Test
  fun aBareNumberStillReadsToTheEdgeOfItsRange() {
    assertEquals(3, decodePlan(PositiveCount.Serializer, "3").value)
    assertEquals(0.5, decodePlan(SamplingTemperature.Serializer, "5e-1").value, 0.0)
    assertEquals(UInt.MAX_VALUE, decodePlan(RuntimeFlagRef.serializer(), apkRef(""""ctx_size":4294967295""")).ctxSize)
    refuses(RuntimeFlagRef.serializer(), apkRef(""""ctx_size":4294967296"""))
    assertEquals(
      ULong.MAX_VALUE,
      decodePlan(BenchmarkFlagRef.serializer(), apkBenchmarkRef("""{"max_wait_secs":18446744073709551615}""")).readiness?.maxWaitSecs,
    )
    assertEquals(true, decodePlan(BenchmarkFlagRef.serializer(), apkBenchmarkRef("""{"skip_thermal":true}""")).readiness?.skipThermal)
  }

  @Test
  fun aBlankStringIsRefusedWhereTheCrateWantsNonBlank() {
    assertThrows(ModelError.EmptyValue::class.java) { NonEmptyString.of("   ") }
    assertThrows(ModelError.EmptyValue::class.java) { NonEmptyString.of("　") }
    assertEquals(" b1 ", NonEmptyString.of(" b1 ").value)
    refuses(Runtime.serializer(), apkRuntime(""""repository_url":"github.com/a/b","repository_version":"  """"))
  }

  @Test
  fun aResourceUrlIsTrimmedAndHeldToTheCratesPattern() {
    assertEquals("https://h/a.gguf", ResourceUrl.of(" https://h/a.gguf\n").value)
    assertThrows(ModelError.InvalidResourceUrl::class.java) { ResourceUrl.of("https://\nevil") }
    assertEquals("https://h/a\nb", ResourceUrl.of("https://h/a\nb").value)
  }

  @Test
  fun aRefusedUrlIsNamedWithoutAnyOfIt() {
    val secret = "hunter2"
    val urls =
      listOf(
        "ftp://h/a.gguf?X-Amz-Signature=$secret",
        "ftp://u:$secret@h/k#tok=$secret",
        "https:/alice:$secret@host/f?next=https://cdn/x",
        "${secret}99://x",
      )
    for (url in urls) refusesWithout(secret, ResourceUrl.Serializer, "\"$url\"")
    refusesWithout(secret, DatasetRepositoryUrl.Serializer, "\"ssh://u:$secret@h/a/b\"")
    refusesWithout(secret, DatasetRepositoryUrl.Serializer, "\"https://u:$secret@github.com/a b\"")
    val url = "https://dev:$secret@mgmt/vault/resources/vault_a/content?token=$secret"
    val vault = """{"type":"gguf_text","source":"vault_url","url":"$url","principal_id":"org_a"}"""
    refusesWithout(secret, Model.serializer(), vault)
  }

  @Test
  fun aBodyNestedPastSerdesLimitIsRefusedNotOverflowed() {
    fun nested(depth: Int) = """{"id":"r#0","completion":"","x":${"[".repeat(depth - 1)}${"]".repeat(depth - 1)}}"""
    decodePlan(BenchmarkEvalCompletion.serializer(), nested(127))
    refuses(BenchmarkEvalCompletion.serializer(), nested(128))
    refuses(BenchmarkEvalCompletion.serializer(), nested(20_000))
    // Brackets inside a string are text, and an escaped quote does not end the string.
    decodePlan(BenchmarkEvalCompletion.serializer(), """{"id":"r#0","completion":"\"${"[".repeat(500)}"}""")
    var deep: JsonElement = JsonArray(emptyList())
    repeat(200) { deep = JsonArray(listOf(deep)) }
    val tree = JsonObject(mapOf("id" to JsonPrimitive("r#0"), "completion" to JsonPrimitive(""), "x" to deep))
    assertThrows(SerializationException::class.java) { decodePlan(BenchmarkEvalCompletion.serializer(), tree) }
  }

  @Test
  fun aFieldSpelledUnderBothItsNamesIsRefused() {
    refuses(Runtime.serializer(), apkRuntime(""""repository_url":"github.com/a/b","source_repo":"github.com/c/d","repository_version":"b1""""))
    refuses(Runtime.serializer(), apkRuntime(""""repository_url":"github.com/a/b","repository_version":"b1","version":"b2""""))
    refuses(SourceRepository.serializer(), """{"repository_url":"github.com/a/b","source_repo":"github.com/c/d","repository_version":"b1"}""")
    val aliased = decodePlan(Runtime.serializer(), apkRuntime(""""source_repo":"github.com/a/b","version":"b1""""))
    assertEquals("github.com/a/b@b1:android-arm64-v8", aliased.toString())
  }

  @Test
  fun aFieldOfTheWrongKindIsARefusalNamingIt() {
    val bodies = mapOf("type" to """{"type":{}}""", "path" to hfModel(""""path":[]"""), "sha256" to hfModel(""""path":"m.gguf","sha256":{}"""))
    for ((field, body) in bodies) {
      val error = assertThrows(SerializationException::class.java) { decodePlan(Model.serializer(), body) }
      assertTrue(error.message, error.message.orEmpty().contains("field `$field`"))
    }
  }

  @Test
  fun aValueOfTheWrongKindIsARefusalNotACrash() {
    decodePlan(BenchmarkDefinition.serializer(), vlSpecDecode())
    for (tag in listOf("{}", "[]", """["llamacpp_apk_pipette"]""")) {
      refuses(Runtime.serializer(), """{"type":$tag,"flavor":"android-arm64-v8"}""")
      refuses(BenchmarkDefinition.serializer(), vlSpecDecode().replace(""""benchmark_type": "vl_spec_decode"""", """"benchmark_type": $tag"""))
      refuses(BenchmarkDefinition.serializer(), vlSpecDecode().replace(""""source": "git"""", """"source": $tag"""))
    }
    assertThrows(SerializationException::class.java) { decodePlan(HfOrg.Serializer, PlanJson.parseToJsonElement("""{"a":"b"}""")) }
    assertThrows(SerializationException::class.java) { decodePlan(HfOrg.Serializer, PlanJson.parseToJsonElement("""["a"]""")) }
  }

  @Test
  fun aLoneSurrogateIsRefusedAsSerdeRefusesIt() {
    refuses(NonEmptyString.Serializer, "\"a\\ud800\"")
    refuses(BenchmarkEvalCompletion.serializer(), """{"id":"r#0","completion":"\udc00"}""")
    refuses(BenchmarkEvalCompletion.serializer(), """{"id":"r#0","\ud800":1,"completion":""}""")
    assertEquals("\ud83d\ude00", decodePlan(NonEmptyString.Serializer, "\"\\ud83d\\ude00\"").value)
  }

  @Test
  fun aBlankDeviceFieldCannotBeBuilt() {
    assertThrows(ModelError.EmptyValue::class.java) { NonEmptyTrimmedString.of(" \t") }
    assertEquals("Pixel 9", NonEmptyTrimmedString.of(" Pixel 9 ").value)
    refuses(
      DeviceInfo.serializer(),
      """{"device_name":"  ","device_form_factor":"phone","device_os_name":"Android","device_os_version":"16",""" +
        """"device_chip_model":"x","device_ram_bytes":1}""",
    )
  }

  @Test
  fun aRefusalNeverQuotesTheBodyItRefused() {
    val secret = "hf_NOT_A_REAL_TOKEN"
    val bodies =
      listOf(
        """{"auth_token":"$secret","x": tru}""",
        """{"model":${hfModel(""""path":"m.gguf","auth_token":"$secret"""")},"runtime":{"type":"mlx_macos_pipette"}}""",
      )
    for (body in bodies) {
      for (serializer in listOf(ClientRunSpec.serializer(), Runtime.serializer(), Model.serializer())) refusesWithout(secret, serializer, body)
    }
  }

  @Test
  fun aSpecsRuntimeFlagsMustBeForItsOwnRuntimeAndModel() {
    val spec =
      decodePlan(
        ClientRunSpec.serializer(),
        """{"benchmark":"vl","model":${hfModel(""""path":"m.gguf"""")},"runtime":${apkRuntime(""""repository_url":"github.com/a/b","repository_version":"b1"""")},
          "runtime_flags":{"benchmark_type":"vl_throughput","runtime_type":"llamacpp_apk_pipette","model_type":"gguf_vision"}}""",
      )
    assertThrows(RunSpecError.RuntimeFlagsForAnotherPair::class.java) { spec.validate() }
  }

  /** Every data class in the package whose constructors are all private, found from the compiled classes so a new one cannot be missed. */
  @Test
  fun aValidatedValueCannotBeCopiedPastItsRule() {
    val types =
      packageClassNames()
        .map { Class.forName("$PACKAGE.$it") }
        .filter { type ->
          type.declaredMethods.any { it.name == "copy" } &&
            type.declaredConstructors.filterNot { it.isSynthetic }.let { it.isNotEmpty() && it.none { ctor -> Modifier.isPublic(ctor.modifiers) } }
        }
    assertTrue("found ${types.map { it.simpleName }}", types.size >= 27)
    for (type in types) {
      for (copy in type.declaredMethods.filter { it.name == "copy" }) {
        assertFalse("${type.simpleName}.copy is public", Modifier.isPublic(copy.modifiers))
      }
    }
  }

  /** The plain class names compiled into this package, read from the classes jar or directory the app's classes load from. */
  private fun packageClassNames(): List<String> {
    val location = File(NonEmptyString::class.java.protectionDomain.codeSource.location.toURI())
    val prefix = PACKAGE.replace('.', '/') + "/"
    val paths =
      if (location.isDirectory) {
        File(location, prefix).listFiles().orEmpty().map { prefix + it.name }
      } else {
        JarFile(location).use { jar -> jar.entries().asSequence().map { it.name }.toList() }
      }
    return paths
      .filter { it.startsWith(prefix) && it.endsWith(".class") && '/' !in it.removePrefix(prefix) }
      .map { it.removePrefix(prefix).removeSuffix(".class") }
  }

  @Test
  fun aBodyMustBeJsonAsSerdeReadsIt() {
    fun completion(extra: String) = """{"id":"r#0","completion":"",$extra}"""
    for (token in listOf("NaN", "01", ".5", "1.", "+1", "'a'", "tru", "1e", "-", "[1,]", "{\"a\":1,}", "\"a\tb\"")) {
      refuses(BenchmarkEvalCompletion.serializer(), completion(""""x":$token"""))
    }
    refuses(BenchmarkEvalCompletion.serializer(), completion(""""x\u0001y":1""").replace("\\u0001", "\u0001"))
    refuses(BenchmarkEvalCompletion.serializer(), completion(""""x":1""") + " x")
    // Stricter than serde, which skips an ignored value of a plain struct unbuilt; it refuses both where it builds the value.
    refuses(BenchmarkEvalCompletion.serializer(), completion(""""x":1e400"""))
    refuses(BenchmarkEvalCompletion.serializer(), completion(""""x":"\ud800""""))
    refuses(BenchmarkDefinition.serializer(), vlSpecDecode().replace(""""benchmark_type"""", """"x": -1${"0".repeat(400)}, "benchmark_type""""))
    decodePlan(BenchmarkEvalCompletion.serializer(), completion(""""x":1.7976931348623157e308"""))
    // Looser than serde, whose fast float parser refuses this spelling of f64::MAX: the one documented corner where the check accepts more.
    decodePlan(BenchmarkEvalCompletion.serializer(), completion(""""x":1.7976931348623158e308"""))
    for (token in listOf("-0.5e3", "0", "null", "true", "false", "[]", "{}", "\"a\\tb\"", "\"\\u00e9\"")) {
      decodePlan(BenchmarkEvalCompletion.serializer(), completion(""""x":$token"""))
    }
  }

  @Test
  fun aQuotedValueInALibraryRefusalIsCutAndTheRestEscaped() {
    val secret = "hf_NOT_A_REAL_TOKEN"
    refusesWithout(secret, ModelFlagRef.serializer(), """{"benchmark_type":"eval","model_type":"gguf_text","reasoning_effort":"$secret\nFORGED"}""")
    refusesWithout(secret, Runtime.serializer(), """{"type":"$secret","flavor":"android-arm64-v8"}""")
    val unknownKey = assertThrows(UnknownFlagField::class.java) { decodePlan(RuntimeFlagRef.serializer(), apkRef(""""x\nFORGED":1""")) }
    assertFalse(unknownKey.message, '\n' in unknownKey.message.orEmpty())
    val forged =
      assertThrows(SerializationException::class.java) {
        decodePlan(ModelFlagRef.serializer(), """{"benchmark_type":"eval","model_type":"gguf_text","reasoning_effort":"a\nFORGED"}""")
      }
    assertFalse(forged.message, '\n' in forged.message.orEmpty())
  }

  @Test
  fun aValueSpellingALibraryRefusalCannotSteerItsRewrite() {
    val secret = "hf_NOT_A_REAL_TOKEN"
    val scope = "a' is not found in the polymorphic scope of '$secret"
    refusesWithout(secret, Runtime.serializer(), """{"type":"$scope","flavor":"android-arm64-v8"}""")
    refusesWithout(secret, DatasetUpstream.serializer(), """{"source":"$scope"}""")
    refusesWithout(secret, Runtime.serializer(), """{"type":"$secret\nJSON input: x","flavor":"android-arm64-v8"}""")
    refusesWithout(secret, EvalSample.serializer(), """{"id":"x","messages":[{"$secret":1}]}""")
    refusesWithout(secret, EvalSample.serializer(), """{"id":"x","messages":[{"$secret":null}]}""")
    refusesWithout(secret, EvalSample.serializer(), """{"id":"x","messages":[{"$secret":[]}]}""")
    for (key in listOf("zz does not contain element with name", "x is not found in the polymorphic scope of 'y'")) {
      assertThrows(UnknownFlagField::class.java) { decodePlan(ModelFlagRef.serializer(), """{"$key":1}""") }
    }
    // A marker spelled inside the excerpt kotlinx appends: under an enum field, under a key the type ignores, and as a body of the wrong kind.
    val marker = "$secret does not contain element with name '"
    refusesWithout(secret, RuntimeFlagRef.serializer(), """{"benchmark_type":{"$marker":1}}""")
    refusesWithout(secret, DatasetUpstream.serializer(), """{"no_source":"$marker"}""")
    refusesWithout(secret, BenchmarkEvalCompletion.serializer(), """["$marker"]""")
    refusesWithout(secret, Runtime.serializer(), apkRuntime(""""repository_url":{"$marker":1},"repository_version":"b1""""))
    refusesWithout(secret, BenchmarkDefinition.serializer(), """{"benchmark_id":"$secret","note":"$marker"}""")
    refusesWithout(secret, EvalSample.serializer(), """{"id":"x","messages":[{"$marker":[]}]}""")
    // A validator's refusal under a model field reads whole, prefixed with its field, and names nothing of the value, an apostrophe included.
    val body = """{"type":"gguf_text","source":"huggingface","org":"it's","repo_name":"r","path":"m.gguf"}"""
    val apostrophe = assertThrows(SerializationException::class.java) { decodePlan(Model.serializer(), body) }
    assertEquals("field `org`: invalid HF org", apostrophe.message)
  }

  @Test
  fun aRefusalMessageIsEscapedWhole() {
    assertEquals("a\\nb\\u{200b}\"c\"", escapedText("a\nb\u200b\"c\""))
  }

  @OptIn(ExperimentalSerializationApi::class)
  @Test
  fun aTreeLiteralThatIsNoJsonValueIsRefused() {
    fun tree(literal: String) =
      JsonObject(mapOf("id" to JsonPrimitive("r#0"), "completion" to JsonPrimitive(""), "x" to JsonUnquotedLiteral(literal)))
    // A literal stands for a number: a container or a string spelled inside one is no number, and would restart the depth count.
    for (literal in listOf("NaN", "[[1]]", "[".repeat(126) + "]".repeat(126), "\"r#0\"", "{}", "1 2")) {
      assertThrows(literal, SerializationException::class.java) { decodePlan(BenchmarkEvalCompletion.serializer(), tree(literal)) }
    }
    decodePlan(BenchmarkEvalCompletion.serializer(), tree("-1.5e3"))
  }

  @Test
  fun aTreeNestedPastSerdesLimitIsRefusedAtTheSameDepth() {
    fun tree(depth: Int): JsonElement {
      var deep: JsonElement = JsonArray(emptyList())
      repeat(depth - 2) { deep = JsonArray(listOf(deep)) }
      return JsonObject(mapOf("id" to JsonPrimitive("r#0"), "completion" to JsonPrimitive(""), "x" to deep))
    }
    decodePlan(BenchmarkEvalCompletion.serializer(), tree(127))
    assertThrows(SerializationException::class.java) { decodePlan(BenchmarkEvalCompletion.serializer(), tree(128)) }
  }

  /** [body] is refused, as text and as a tree, and `secret` appears nowhere in the refusal or its causes. */
  private fun refusesWithout(secret: String, serializer: KSerializer<*>, body: String) {
    val fromText = assertThrows("$body decoded", SerializationException::class.java) { decodePlan(serializer, body) }
    assertFalse(fromText.message, generateSequence<Throwable>(fromText) { it.cause }.any { it.message.orEmpty().contains(secret) })
    val tree = runCatching { PlanJson.parseToJsonElement(body) }.getOrNull() ?: return
    val fromTree = assertThrows("$body decoded as a tree", SerializationException::class.java) { decodePlan(serializer, tree) }
    assertFalse(fromTree.message, generateSequence<Throwable>(fromTree) { it.cause }.any { it.message.orEmpty().contains(secret) })
  }

  private fun refuses(serializer: KSerializer<*>, body: String) {
    assertThrows("$body decoded", SerializationException::class.java) { decodePlan(serializer, body) }
  }

  private fun apkRef(knob: String): String =
    """{"benchmark_type":"decode_throughput","runtime_type":"llamacpp_apk_pipette","model_type":"gguf_text",$knob}"""

  private fun apkBenchmarkRef(readiness: String): String =
    """{"benchmark_type":"decode_throughput","runtime_type":"llamacpp_apk_pipette","model_type":"gguf_text","readiness":$readiness}"""

  private fun apkRuntime(source: String): String = """{"type":"llamacpp_apk_pipette","flavor":"android-arm64-v8",$source}"""

  private fun vlSpecDecode(): String = ContractTest.fixtureText("benchmark/vl_spec_decode.vl-spec-decode-corpus_1.mmspec@1.git.json")

  private fun hfModel(fields: String): String = """{"type":"gguf_text","source":"huggingface","org":"o","repo_name":"r",$fields}"""
}
