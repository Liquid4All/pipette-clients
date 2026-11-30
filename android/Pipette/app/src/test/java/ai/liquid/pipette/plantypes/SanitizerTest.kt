package ai.liquid.pipette.plantypes

import kotlinx.serialization.DeserializationStrategy
import kotlinx.serialization.ExperimentalSerializationApi
import kotlinx.serialization.MissingFieldException
import kotlinx.serialization.Serializable
import kotlinx.serialization.SerializationException
import kotlinx.serialization.builtins.serializer
import kotlinx.serialization.descriptors.SerialDescriptor
import kotlinx.serialization.encoding.Decoder
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNames
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * The exact words of every refusal the decode entry point rewrites or passes through, on both [decodePlan] overloads, and of the syntax check and
 * escaping beneath it: a rewrite that drifts, or a branch no other test reaches, fails here.
 */
class SanitizerTest {
  private companion object {
    const val SECRET = "hf_NOT_A_REAL_TOKEN"
  }

  @Test
  fun eachLibraryRefusalReadsTheSameRewriteFromBothOverloads() {
    val completion = BenchmarkEvalCompletion.serializer()
    refusesWith(
      "ai.liquid.pipette.plantypes.ReasoningEffort does not contain an element with that name",
      ModelFlagRef.serializer(),
      """{"benchmark_type":"eval","model_type":"gguf_text","reasoning_effort":"$SECRET"}""",
    )
    refusesWith("unknown variant of a tagged type", Runtime.serializer(), """{"type":"$SECRET","flavor":"android-arm64-v8"}""")
    for (scalar in listOf("5", "true")) {
      refusesWith("invalid type: expected a string, got a number or boolean", completion, """{"id":$scalar,"completion":""}""")
      refusesWith(
        "invalid type: expected a string, got a number or boolean",
        EvalSample.serializer(),
        """{"id":"x","messages":[{"$SECRET":$scalar}]}""",
      )
    }
    refusesWith("invalid type: null, expected a string", completion, """{"id":null,"completion":""}""")
    refusesWith("invalid type: null, expected a string", EvalSample.serializer(), """{"id":"x","messages":[{"$SECRET":null}]}""")
    for (tag in listOf("", """"type":null,""")) {
      refusesWith("missing field: the tag of a tagged type is absent or null", Runtime.serializer(), """{$tag"flavor":"android-arm64-v8"}""")
    }
    refusesWith("missing field: the tag of a tagged type is absent or null", DatasetUpstream.serializer(), """{"source":null}""")
  }

  @Test
  fun aMissingFieldKeepsItsTypeAndItsWords() {
    for (decode in overloads(BenchmarkEvalCompletion.serializer(), """{"completion":""}""")) {
      val error = assertThrows(MissingFieldException::class.java) { decode() }
      assertEquals(
        "Field 'id' is required for type with serial name 'ai.liquid.pipette.plantypes.BenchmarkEvalCompletion', but it was missing",
        error.message,
      )
    }
  }

  @Test
  fun aValidatorRefusalThrownOutsideDecodeCheckedStaysTheMirrorsOwn() {
    val unwrapped = throwing { ModelError.InvalidOrg() }
    for (decode in overloads(unwrapped, "{}")) {
      val error = assertThrows(SerializationException::class.java) { decode() }
      assertEquals("invalid HF org", error.message)
      assertTrue(error.cause is ModelError.InvalidOrg)
    }
  }

  @Test
  fun aValueOfTheWrongKindKeepsWhereItStoppedButNotWhatItSaid() {
    for (thrown in listOf(IllegalArgumentException(SECRET), IndexOutOfBoundsException(SECRET))) {
      for (decode in overloads(throwing { thrown }, "{}")) {
        val error = assertThrows(SerializationException::class.java) { decode() }
        assertEquals("invalid type: a JSON value of the wrong kind (${thrown.javaClass.simpleName})", error.message)
        assertNull(error.cause)
        assertArrayEquals(thrown.stackTrace, error.stackTrace)
      }
    }
  }

  @Test
  fun aRewriteIsItsOwnFixedPoint() {
    val rewrites =
      listOf(
        "x does not contain an element with that name",
        "unknown variant of a tagged type",
        "invalid type: expected a string, got a number or boolean",
        "invalid type: null, expected a string",
        "missing field: the tag of a tagged type is absent or null",
      )
    for (rewrite in rewrites) assertEquals(rewrite, safeRefusal(rewrite))
  }

  @Test
  fun aLoneSurrogateOrABadEscapeIsRefusedByTheSyntaxCheck() {
    syntaxRefuses("invalid unicode code point at line 1 column 3", "\"a\ud800\"")
    syntaxRefuses("invalid unicode code point at line 1 column 2", "\"\udc00\ud800\"")
    syntaxRefuses("lone leading surrogate in hex escape at line 1 column 8", "\"\\ud800\"")
    syntaxRefuses("lone leading surrogate in hex escape at line 1 column 14", "\"\\ud800\\u0041\"")
    syntaxRefuses("lone trailing surrogate in hex escape at line 1 column 8", "\"\\udc00\"")
    syntaxRefuses("invalid escape at line 1 column 3", "\"\\x\"")
    syntaxRefuses("invalid escape at line 1 column 3", "\"\\u12\"")
    StrictJsonSyntax.check("\"\\ud83d\\ude00\"")
    StrictJsonSyntax.check("\"\ud83d\ude00\"")
  }

  @Test
  fun aSyntaxRefusalSpeaksAsSerdeAndNamesWhereItStopped() {
    syntaxRefuses("EOF while parsing a value at line 1 column 0", "")
    syntaxRefuses("EOF while parsing an object at line 1 column 1", "{")
    syntaxRefuses("EOF while parsing an object at line 1 column 4", """{"a"""")
    syntaxRefuses("EOF while parsing a value at line 1 column 5", """{"a":""")
    syntaxRefuses("EOF while parsing a list at line 1 column 1", "[")
    syntaxRefuses("EOF while parsing a list at line 1 column 2", "[1")
    syntaxRefuses("EOF while parsing a value at line 1 column 3", "[1,")
    syntaxRefuses("trailing comma at line 1 column 8", """{"a":1,}""")
    syntaxRefuses("trailing comma at line 1 column 4", "[1,]")
    syntaxRefuses("key must be a string at line 1 column 2", "{1:2}")
    syntaxRefuses("expected `:` at line 1 column 5", """{"a"1}""")
    syntaxRefuses("expected `,` or `}` at line 1 column 8", """{"a":1 "b":2}""")
    syntaxRefuses("expected `,` or `]` at line 1 column 4", "[1 2]")
    syntaxRefuses("expected ident at line 2 column 11", "{\n  \"a\": tru\n}")
    syntaxRefuses("trailing characters at line 1 column 3", "1 2")
    // A column counts UTF-8 bytes, as serde's does: the two-byte letter takes two.
    syntaxRefuses("expected value at line 1 column 8", "[\"\u00e9\", x]")
    // A tree's literal has no place in any text, so its refusal names none.
    val literal = assertThrows(SerializationException::class.java) { StrictJsonSyntax.checkNumber("1 2") }
    assertEquals("expected value", literal.message)
    // The text overload names the position as the check refused it.
    val fromText = assertThrows(SerializationException::class.java) { decodePlan(BenchmarkEvalCompletion.serializer(), """{"id":"r#0",}""") }
    assertEquals("trailing comma at line 1 column 13", fromText.message)
  }

  @Test
  fun aHandBuiltTreeIsWalkedForWhatTheTextCheckWouldRefuse() {
    fun tree(vararg fields: Pair<String, JsonElement>) = JsonObject(mapOf("id" to JsonPrimitive("r#0"), "completion" to JsonPrimitive("")) + fields)
    val serializer = BenchmarkEvalCompletion.serializer()
    for (bad in
      listOf(tree("x" to JsonPrimitive("a\ud800")), tree("\udc00" to JsonPrimitive(1)), tree("completion" to JsonPrimitive("\ud800\ud800")))) {
      val error = assertThrows(SerializationException::class.java) { decodePlan(serializer, bad) }
      assertEquals("invalid unicode code point: a lone surrogate", error.message)
    }
    assertEquals("\ud83d\ude00", decodePlan(serializer, tree("completion" to JsonPrimitive("\ud83d\ude00"))).completion)
  }

  @Test
  fun everyCharacterALogCouldMisreadIsEscaped() {
    assertEquals("a\\nb\\u{200b}\"c\"", escapedText("a\nb\u200b\"c\""))
    assertEquals("\\r\\t\\u{1f600}\\u{d800}\\", escapedText("\r\t\ud83d\ude00\ud800\\"))
    assertEquals("\"a\\\"b\\\\c\\n\\u{d800}\"", escapedText("a\"b\\c\n\ud800", quoted = true))
    for (value in listOf("a\"b\\c", "\r\t\u0000\u007f", "\ud83d\ude00\udc00")) assertEquals(escapedQuoted(value), escapedText(value, quoted = true))
  }

  @Test
  fun anUnknownFlagKeyIsRefusedByNameEscaped() {
    val key = "x\u200b\""
    val body = """{"benchmark_type":"decode_throughput","runtime_type":"llamacpp_apk_pipette","model_type":"gguf_text","x\u200b\"":1}"""
    for (decode in overloads(RuntimeFlagRef.serializer(), body)) {
      val error = assertThrows(UnknownFlagField::class.java) { decode() }
      assertEquals(key, error.name)
      assertTrue(error.message, error.message.orEmpty().startsWith("unknown field \"x\\u{200b}\\\"\", expected one of `"))
    }
  }

  @Test
  fun theDoomloopKeyIsReadAndNeverWrittenBack() {
    val ref = """"benchmark_type":"decode_throughput","runtime_type":"llamacpp_apk_pipette","model_type":"gguf_text""""
    val plain = decodePlan(BenchmarkFlagRef.serializer(), "{$ref}")
    for (decode in overloads(BenchmarkFlagRef.serializer(), """{$ref,"doomloop":{"window":[1,{"a":null}],"on":true}}""")) {
      val absorbed = decode()
      assertEquals(plain, absorbed)
      assertFalse(PlanJson.encodeToString(BenchmarkFlagRef.serializer(), absorbed).contains("doomloop"))
    }
  }

  @OptIn(ExperimentalSerializationApi::class) @Serializable private data class Aliased(@JsonNames("old_name") val name: String)

  @Test
  fun aFieldsAlternativeNameIsNoUnknownField() {
    val serializer = DenyUnknownFields(Aliased.serializer())
    assertEquals(Aliased("a"), decodePlan(serializer, """{"old_name":"a"}"""))
    val error = assertThrows(UnknownFlagField::class.java) { decodePlan(serializer, """{"name":"a","other":1}""") }
    assertEquals("unknown field \"other\", expected one of `name`", error.message)
  }

  /** `body` is refused with exactly `message` by both overloads, and no part of [SECRET] reaches the refusal or its causes. */
  private fun refusesWith(message: String, serializer: DeserializationStrategy<*>, body: String) {
    for (decode in overloads(serializer, body)) {
      val error = assertThrows(body, SerializationException::class.java) { decode() }
      assertEquals(body, message, error.message)
      assertFalse(generateSequence<Throwable>(error) { it.cause }.any { it.message.orEmpty().contains(SECRET) })
    }
  }

  private fun syntaxRefuses(message: String, text: String) {
    val error = assertThrows(text, SerializationException::class.java) { StrictJsonSyntax.check(text) }
    assertEquals(text, message, error.message)
  }

  /** Decoding `body` through each [decodePlan] overload: from the text, and from the tree kotlinx parses it to. */
  private fun <T> overloads(serializer: DeserializationStrategy<T>, body: String): List<() -> T> =
    listOf({ decodePlan(serializer, body) }, { decodePlan(serializer, PlanJson.parseToJsonElement(body)) })

  /** A deserializer that fails with what `failure` builds, as a hand-written serializer calling a validator or kotlinx's tree reader might. */
  private fun throwing(failure: () -> Throwable): DeserializationStrategy<Nothing> =
    object : DeserializationStrategy<Nothing> {
      override val descriptor: SerialDescriptor = String.serializer().descriptor

      override fun deserialize(decoder: Decoder): Nothing = throw failure()
    }
}
