package ai.liquid.pipette.plantypes

import kotlinx.serialization.SerializationException
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.jsonObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * The hand-written [Model] serde and what a model's identity is: what a decode accepts and writes back, what a refusal names, and what equality,
 * hashing and display leave out.
 */
class ModelTest {
  private companion object {
    const val SECRET = "hf_secretTokenValue"
    const val VAULT = """"principal_id":"org_01936d""""
    const val LABEL = """"custom_label":"acme LFM3 q4""""
  }

  @Test
  fun anAuthTokenIsReadButNeverWritten() {
    val bodies =
      listOf(
        hfText(""""path":"m.gguf","auth_token":"$SECRET""""),
        """{"type":"gguf_vision","source":"huggingface","org":"o","repo_name":"r","model":"m.gguf","mmproj":"p.gguf","auth_token":"$SECRET"}""",
      )
    for (body in bodies) {
      val model = decodePlan(Model.serializer(), body)
      assertEquals(SECRET, model.authToken?.value)
      assertNull(model.withoutAuthToken.authToken)
      val written = encode(model)
      assertFalse(written.toString(), "auth_token" in written)
      assertFalse(written.toString(), written.toString().contains(SECRET))
      assertEquals(written, encode(model.withoutAuthToken))
    }
  }

  @Test
  fun aNullOptionalReadsAsAbsent() {
    val pairs =
      listOf(
        hfText(""""path":"m.gguf"""") to hfText(""""path":"m.gguf","revision":null,"sha256":null,"auth_token":null"""),
        vaultText("") to vaultText(""","sha256":null,"custom_label":null"""),
        hfVision("") to hfVision(""","model_sha256":null,"mmproj_sha256":null,"revision":null"""),
      )
    for ((plain, nulled) in pairs) {
      val written = encode(decodePlan(Model.serializer(), nulled))
      assertEquals(encode(decodePlan(Model.serializer(), plain)), written)
      assertFalse(written.toString(), written.values.any { it.toString() == "null" })
    }
  }

  @Test
  fun aCustomLabelIsNoPartOfIdentity() {
    val pairs = listOf(vaultText("") to vaultText(",$LABEL"), vaultVision("") to vaultVision(",$LABEL"))
    for ((plainBody, labelledBody) in pairs) {
      val plain = decodePlan(Model.serializer(), plainBody)
      val labelled = decodePlan(Model.serializer(), labelledBody)
      assertEquals(plain, labelled)
      assertEquals(plain.hashCode(), labelled.hashCode())
      assertEquals(1, setOf(plain, labelled).size)
      assertEquals(plain.toString(), labelled.toString())
      // Guards the premise: the two differ on the wire, and only by the label.
      assertEquals(JsonPrimitive("acme LFM3 q4"), encode(labelled)["custom_label"])
      assertNull(encode(plain)["custom_label"])
      assertEquals(encode(plain), encode(labelled.withoutCustomLabel))
    }
  }

  @Test
  fun aModelIsNamedByItsCoordinates() {
    assertEquals("o/r@main:m.gguf", decodePlan(Model.serializer(), hfText(""""revision":"main","path":"m.gguf"""")).toString())
    assertEquals("o/r:m.gguf+o/r:p.gguf", decodePlan(Model.serializer(), hfVision("")).toString())
    assertEquals("/vault/resources/vault_1/content", decodePlan(Model.serializer(), vaultText("")).toString())
    assertEquals(
      "models/m.gguf+models/p.gguf",
      decodePlan(Model.serializer(), """{"type":"gguf_vision","source":"relative_files","model":"models/m.gguf","mmproj":"models/p.gguf"}""")
        .toString(),
    )
    val other = decodePlan(Model.serializer(), hfText(""""revision":"v2","path":"m.gguf""""))
    assertNotEquals(decodePlan(Model.serializer(), hfText(""""revision":"main","path":"m.gguf"""")), other)
  }

  @Test
  fun everyPastedRepositoryFormIsOneRepository() {
    val forms =
      listOf(
        "github.com/a/b",
        "https://github.com/a/b",
        "http://github.com/a/b/",
        "https://github.com/a/b.git",
        "ssh://git@github.com/a/b.git",
        "git@github.com:a/b.git",
        "git://github.com/a/b",
        "  https://user:token@github.com/a/b.git/  ",
      )
    for (form in forms) assertEquals(form, "github.com/a/b", RepositoryUrl.of(form).value)
    assertEquals("a/b", RepositoryUrl.of("github.com/a/b").orgRepo)
  }

  @Test
  fun anAliasedRuntimeIsWrittenUnderItsCanonicalNames() {
    val aliased = """{"type":"llamacpp_apk_pipette","flavor":"android-arm64-v8","source_repo":"https://github.com/a/b.git","version":"b1"}"""
    val written = PlanJson.encodeToJsonElement(Runtime.serializer(), decodePlan(Runtime.serializer(), aliased)).jsonObject
    assertEquals(JsonPrimitive("github.com/a/b"), written["repository_url"])
    assertEquals(JsonPrimitive("b1"), written["repository_version"])
    assertFalse(written.toString(), "source_repo" in written || "version" in written)
  }

  @Test
  fun aFieldOfTheWrongKindIsRefusedInSerdesWords() {
    val refusals =
      mapOf(
        hfText(""""org":5,"path":"m.gguf"""").replace(""""org":"o",""", "") to "field `org`: invalid type: number, expected a string",
        hfText(""""path":true""") to "field `path`: invalid type: boolean, expected a string",
        hfText(""""path":{}""") to "field `path`: invalid type: map, expected a string",
        hfText(""""path":[]""") to "field `path`: invalid type: sequence, expected a string",
        hfText(""""path":null""") to "field `path`: invalid type: null, expected a string",
        hfText(""""revision":"main"""") to "missing field `path`",
        """{"type":"gguf_text","source":0,"path":"m.gguf"}""" to "field `source`: invalid type: number, expected a string",
      )
    for ((body, message) in refusals) {
      val error = assertThrows(body, SerializationException::class.java) { decodePlan(Model.serializer(), body) }
      assertEquals(body, message, error.message)
      assertNull(body, error.cause)
    }
  }

  @Test
  fun aValidatorsRefusalIsPrefixedWithItsFieldAndKeepsItsType() {
    val body = hfText(""""path":"m.gguf","sha256":"not-a-digest"""")
    val error = assertThrows(SerializationException::class.java) { decodePlan(Model.serializer(), body) }
    assertEquals("field `sha256`: invalid sha256 digest", error.message)
    assertTrue(error.cause is ModelError.InvalidSha256)
  }

  @Test
  fun aRefusalKotlinxBuiltKeepsNoCause() {
    val fields = WireFields(JsonObject(mapOf("kind" to JsonPrimitive("hf_secretTokenValue"))))
    val error = assertThrows(SerializationException::class.java) { fields.optional("kind", ModelType.serializer()) }
    assertTrue(error.message, error.message.orEmpty().startsWith("field `kind`: "))
    assertNull(error.cause)
    assertFalse(error.message, error.message.orEmpty().contains(SECRET))
  }

  @Test
  fun anUnknownTagIsAnUnknownVariantNamingTheKnownOnes() {
    val refusals =
      mapOf(
        """{"type":"mlx","source":"huggingface"}""" to "unknown variant `mlx`, expected one of `gguf_text`, `gguf_vision`",
        """{"type":"$SECRET","source":"huggingface"}""" to "unknown variant, expected one of `gguf_text`, `gguf_vision`",
        // A lowercase token, a lowercase hex digest and an id all fit any tag-shaped pattern: only a word the crate spells is ever named.
        """{"type":"hf_notarealtoken0123456789","source":"huggingface"}""" to "unknown variant, expected one of `gguf_text`, `gguf_vision`",
        """{"type":"deadbeefcafebabe0123456789abcdef","source":"huggingface"}""" to "unknown variant, expected one of `gguf_text`, `gguf_vision`",
        """{"type":"gguf_text","source":"org_notarealid01","path":"m.gguf"}""" to
          "unknown variant, expected one of `huggingface`, `relative_file`, `absolute_file`, `url`, `vault_url`",
        """{"type":"gguf_text","source":"vault_archive","path":"m.gguf"}""" to
          "unknown variant `vault_archive`, expected one of `huggingface`, `relative_file`, `absolute_file`, `url`, `vault_url`",
        """{"type":"gguf_text","source":"relative_dir","path":"m.gguf"}""" to
          "unknown variant `relative_dir`, expected one of `huggingface`, `relative_file`, `absolute_file`, `url`, `vault_url`",
        """{"type":"gguf_text","source":"absolute_dir","path":"m.gguf"}""" to
          "unknown variant `absolute_dir`, expected one of `huggingface`, `relative_file`, `absolute_file`, `url`, `vault_url`",
        """{"type":"gguf_vision","source":"x y","model":"m"}""" to
          "unknown variant, expected one of `huggingface`, `relative_files`, `absolute_files`, `url`, `vault_url`",
      )
    for ((body, message) in refusals) {
      val error = assertThrows(body, SerializationException::class.java) { decodePlan(Model.serializer(), body) }
      assertEquals(body, message, error.message)
    }
  }

  @Test
  fun everyDigestRoundTripsUnderItsOwnName() {
    val (a, b, c) = listOf("a", "b", "c").map { it.repeat(64) }
    val bodies =
      listOf(
        """{"type":"gguf_text","source":"url","url":"https://h/m.gguf","sha256":"$a"}""",
        """{"type":"gguf_text","source":"vault_url","url":"/vault/resources/vault_1/content","sha256":"$a",$VAULT}""",
        """{"type":"gguf_text","source":"huggingface","org":"o","repo_name":"r","path":"m.gguf","sha256":"$a"}""",
        """{"type":"gguf_vision","source":"huggingface","org":"o","repo_name":"r",""" +
          """"model":"m.gguf","model_sha256":"$b","mmproj":"p.gguf","mmproj_sha256":"$c"}""",
        """{"type":"gguf_vision","source":"url","model":"https://h/m.gguf","model_sha256":"$b","mmproj":"https://h/p.gguf","mmproj_sha256":"$c"}""",
        """{"type":"gguf_vision","source":"vault_url","model":"/vault/resources/vault_1/content","model_sha256":"$b",""" +
          """"mmproj":"/vault/resources/vault_2/content","mmproj_sha256":"$c",$VAULT}""",
      )
    for (body in bodies) {
      assertEquals(body, PlanJson.parseToJsonElement(body), encode(decodePlan(Model.serializer(), body)))
    }
  }

  private fun encode(model: Model): JsonObject = (PlanJson.encodeToJsonElement(Model.serializer(), model) as JsonElement).jsonObject

  private fun hfText(fields: String): String = """{"type":"gguf_text","source":"huggingface","org":"o","repo_name":"r",$fields}"""

  private fun hfVision(extra: String): String =
    """{"type":"gguf_vision","source":"huggingface","org":"o","repo_name":"r","model":"m.gguf","mmproj":"p.gguf"$extra}"""

  private fun vaultText(extra: String): String = """{"type":"gguf_text","source":"vault_url","url":"/vault/resources/vault_1/content",$VAULT$extra}"""

  private fun vaultVision(extra: String): String =
    """{"type":"gguf_vision","source":"vault_url","model":"/vault/resources/vault_1/content",""" +
      """"mmproj":"/vault/resources/vault_2/content",$VAULT$extra}"""
}
