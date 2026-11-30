package ai.liquid.pipette.plantypes

import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put
import org.junit.Assert.assertEquals
import org.junit.Test

/** [canonicalJson], held to the crate's `canonical_json` as `descriptor.rs` and iOS's `DescriptorTests` pin it. */
class DescriptorTest {
  private fun parsed(json: String): String = canonicalJson(PlanJson.parseToJsonElement(json))

  @Test
  fun keysSortAndWhitespaceIsDropped() {
    assertEquals(
      """{"flavor":"macos-arm64","type":"mlx","version":"0.31.3"}""",
      parsed("""{ "type": "mlx", "version": "0.31.3", "flavor": "macos-arm64" }"""),
    )
    // The same value in another spelling is the same string: the property the server's digest rests on.
    assertEquals(parsed("""{"a":1,"b":2}"""), parsed("""{"b":2,"a":1}"""))
  }

  @Test
  fun keysSortAtEveryDepthAndArraysKeepTheirOrder() {
    assertEquals("""{"a":{"c":[3,1,2],"d":{"e":null,"f":true}},"b":false}""", parsed("""{"b":false,"a":{"d":{"f":true,"e":null},"c":[3,1,2]}}"""))
    assertEquals("""[{"a":1,"b":2},{"c":3}]""", parsed("""[{"b":2,"a":1},{"c":3}]"""))
  }

  @Test
  fun aSlashIsNotEscaped() {
    // Android's framework org.json writes `\/`; serde and Swift (with `.withoutEscapingSlashes`) do not, and the descriptor must be one string.
    assertEquals(""""github.com/ggml-org/llama.cpp"""", canonicalJson(JsonPrimitive("github.com/ggml-org/llama.cpp")))
    assertEquals("""{"repository_url":"github.com/ggml-org/llama.cpp"}""", parsed("""{"repository_url":"github.com\/ggml-org\/llama.cpp"}"""))
  }

  @Test
  fun quotesAndControlsAreEscapedAsSerdeEscapesThem() {
    assertEquals(""""a\"b\\c\n\r\t\b\f\u0001\u001f"""", canonicalJson(JsonPrimitive("a\"b\\c\n\r\t\b\u000C\u0001\u001F")))
    // DEL is not a C0 control, so serde leaves it bare.
    assertEquals("\"\u007F\"", canonicalJson(JsonPrimitive("\u007F")))
  }

  @Test
  fun unicodeIsWrittenAsItself() {
    assertEquals("\"caf\u00e9 \u4e2d\u6587 \uD83D\uDE00\"", canonicalJson(JsonPrimitive("caf\u00e9 \u4e2d\u6587 \uD83D\uDE00")))
    // An escape on the way in is the character on the way out.
    assertEquals("\"\u00e9\"", parsed("\"\\u00e9\""))
  }

  @Test
  fun keysSortByCodePointAsTheCratesByteSortDoes() {
    // U+FF5E sorts before U+1F600 by code point (and by UTF-8 byte), but after it by UTF-16 unit, where the emoji's high surrogate is 0xD83D.
    val wide = "\uFF5E"
    val astral = "\uD83D\uDE00"
    val value = JsonObject(mapOf(astral to JsonPrimitive(2), wide to JsonPrimitive(1), "a" to JsonPrimitive(0)))
    assertEquals("{\"a\":0,\"$wide\":1,\"$astral\":2}", canonicalJson(value))
  }

  @Test
  fun integersKeepTheirDigitsAndDecimalsKeepTheirFraction() {
    // `1` and `1.0` are distinct values in the crate's canonical form, so they must be distinct strings.
    assertEquals("""{"a":1,"b":1.0}""", parsed("""{"a":1,"b":1.0}"""))
    assertEquals("""{"n":-42,"u":4294967295,"z":0}""", parsed("""{"z":0,"n":-42,"u":4294967295}"""))
    assertEquals("18446744073709551615", parsed("18446744073709551615"))
    // Encoded rather than parsed: the mirror writes counts as integers and floats through Kotlin's `Double.toString`.
    assertEquals(
      """{"count":4096,"f":0.6,"ratio":1.5}""",
      canonicalJson(
        buildJsonObject {
          put("count", 4096)
          put("ratio", 1.5)
          put("f", 0.6)
        }
      ),
    )
  }

  @Test
  fun floatsAreWrittenInSerdesLayout() {
    // Kotlin writes these `1.0E20`, `1.0E-7`, `1.0E7`; serde (zmij) writes the left-hand spellings.
    assertEquals("1e+20", canonicalJson(JsonPrimitive(1e20)))
    assertEquals("1.5e+20", canonicalJson(JsonPrimitive(1.5e20)))
    assertEquals("1e-7", canonicalJson(JsonPrimitive(1e-7)))
    assertEquals("10000000.0", canonicalJson(JsonPrimitive(1e7)))
    assertEquals("1000000000000000.0", canonicalJson(JsonPrimitive(1e15)))
    assertEquals("1e+16", canonicalJson(JsonPrimitive(1e16)))
    assertEquals("0.00001", canonicalJson(JsonPrimitive(1e-5)))
    assertEquals("1e-6", canonicalJson(JsonPrimitive(1e-6)))
    assertEquals("0.0", canonicalJson(JsonPrimitive(0.0)))
    assertEquals("-0.0", canonicalJson(JsonPrimitive(-0.0)))
    assertEquals("-0.0", parsed("-0"))
    assertEquals("-2.5", canonicalJson(JsonPrimitive(-2.5)))
    // A parsed decimal is the value, not its text: serde reads `1.50` as 1.5 and `1E2` as 100.0.
    assertEquals("[1.5,100.0]", parsed("[1.50,1E2]"))
    assertEquals("null", canonicalJson(JsonPrimitive(Double.NaN)))
  }

  @Test
  fun literalsAndNullAreBare() {
    assertEquals("""[true,false,null]""", canonicalJson(JsonArray(listOf(JsonPrimitive(true), JsonPrimitive(false), JsonNull))))
    // A string that reads like a literal stays a string.
    assertEquals("""["true","1"]""", canonicalJson(JsonArray(listOf(JsonPrimitive("true"), JsonPrimitive("1")))))
  }

  /** The mirror's flag `submissionValue` and [canonicalJson] sort and print alike, so the payload can use either for the same bytes. */
  @Test
  fun aFlagSubmissionValueIsItsCanonicalForm() {
    val ref =
      RuntimeFlagRef(
        BenchmarkType.DECODE_THROUGHPUT,
        RuntimeType.LLAMACPP_APK_PIPETTE,
        ModelType.GGUF_TEXT,
        numberGpuLayers = 99u,
        ctxSize = 4096u,
        nUbatch = 512u,
        loadMode = LlamacppLoadMode.READ,
      )
    val flat = PlanJson.encodeToJsonElement(RuntimeFlagRef.serializer(), ref) as JsonObject
    val knobs = JsonObject(flat - setOf("benchmark_type", "runtime_type", "model_type"))
    assertEquals("""{"ctx_size":4096,"load_mode":"none","n_ubatch":512,"number_gpu_layers":99}""", canonicalJson(knobs))
    assertEquals(canonicalJson(knobs), ref.resolve().submissionValue())
  }
}
