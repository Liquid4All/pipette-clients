package ai.liquid.pipette.plantypes

import kotlinx.serialization.ExperimentalSerializationApi
import kotlinx.serialization.KSerializer
import kotlinx.serialization.SerializationException
import kotlinx.serialization.json.JsonUnquotedLiteral
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertSame
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * The validated scalars themselves, tested directly rather than through a plan that happens to build one: the case tables of the crate's
 * `huggingface.rs`, `location.rs` and `principal.rs`, ported with iOS's `PrimitivesTests`, and what a refusal may say about the value it refused.
 */
class PrimitivesTest {
  @Test
  fun anHfSegmentStartsWithALetterOrDigit() {
    accepts(HfOrg::of, "meta-llama", "LiquidAI", "a", "x_y.z-0", "0digits-can-start", "with..double-dot")
    refuses(HfOrg::of, "", "bad org!", "-leading-dash", ".leading-dot", "_leading-underscore", "trailing space ")
    accepts(HfRepoName::of, "LFM2.5-350M-GGUF", "LFM2-350M-4bit")
    refuses(HfRepoName::of, "", "b/c", ".hidden")
  }

  @Test
  fun aRevisionIsRefShaped() {
    accepts(HfRevision::of, "main", "v1.0", "v1.2.3", "refs/pr/3", "a1b2c3d4e5f6")
    refuses(HfRevision::of, "", "-leading-dash", "/leading", "has space")
  }

  /** `.` and `..` match the segment character class, so the exclusion is by name; a reader could mistake it for redundant. */
  @Test
  fun aRepoSubpathIsRelativeToTheRepo() {
    accepts(RepoSubpath::of, "4bit", "variants/mlx-4bit", "Q4_K_M.gguf", "dir/weights.gguf", "weights.safetensors", "a.b_c-d/e")
    refuses(RepoSubpath::of, "", "win\\weights.gguf", "/abs", "../escape", "dir/../seg", "dir//seg", "dir/./seg", "..", "./seg", "dir/.")
  }

  @Test
  fun parseOrgRepoSplitsOnTheFirstSlash() {
    val repo = HfRepo.parseOrgRepo("mlx-community/LFM2-350M-4bit")
    assertEquals("mlx-community", repo.org.value)
    assertEquals("LFM2-350M-4bit", repo.repoName.value)
    assertEquals("mlx-community/LFM2-350M-4bit", repo.toString())
    val missing = assertThrows(ModelError.RepoMissingSeparator::class.java) { HfRepo.parseOrgRepo("just-a-name") }
    assertEquals("HF repo must be in the form `org/repo_name`", missing.message)
    assertThrows(ModelError.InvalidOrg::class.java) { HfRepo.parseOrgRepo(".bad/repo") }
    assertThrows(ModelError.InvalidRepoName::class.java) { HfRepo.parseOrgRepo("good/") }
    val nested = assertThrows(ModelError.InvalidRepoName::class.java) { HfRepo.parseOrgRepo("a/b/c") }
    assertEquals("invalid HF repo name", nested.message)
  }

  /** A revision is identity, a credential is not, and the reference carries the revision while the slug stays bare. */
  @Test
  fun repoIdentityCountsTheRevisionAndIgnoresTheToken() {
    val bare = HfRepo.parseOrgRepo("org/repo")
    val tokened = bare.copy(authToken = AuthToken.of("hf_secret"))
    val pinned = bare.copy(revision = HfRevision.of("v1.2.3"))
    assertEquals(bare, tokened)
    assertEquals(bare.hashCode(), tokened.hashCode())
    assertNotEquals(bare, pinned)
    assertEquals("org/repo", bare.reference)
    assertEquals("org/repo@v1.2.3", pinned.reference)
    assertEquals("org/repo", pinned.toString())
    assertEquals(null, pinned.copy(authToken = AuthToken.of("hf_secret")).withoutAuthToken.authToken)
  }

  @Test
  fun anAuthTokenIsTrimmedAndNeverRendered() {
    val token = AuthToken.of(" hf_pasted\n")
    assertEquals("hf_pasted", token.value)
    assertEquals("<redacted>", token.toString())
    assertEquals("<redacted>", "$token")
    val blank = assertThrows(ModelError.InvalidAuthToken::class.java) { AuthToken.of(" \n") }
    assertEquals("the HF access token is empty", blank.message)
  }

  @Test
  fun aResourceUrlHasAFetchableScheme() {
    accepts(ResourceUrl::of, "https://example.com/a.gguf", "http://example.com/a.gguf", "file:///models/a.gguf")
    refuses(ResourceUrl::of, "ftp://example.com/a.gguf", "example.com/a.gguf", "", "   ", "https://")
    assertEquals("https://example.com/a.gguf", ResourceUrl.of(" https://example.com/a.gguf\n").value)
  }

  /** `blobs/a..b.gguf` guards the boundary between the two rules: `..` is refused as a whole segment, not wherever it appears in a name. */
  @Test
  fun aRelativePathIsAStoreCoordinate() {
    accepts(RelativePath::of, "models/m", "./local/m", "entry/blobs/Q4.gguf", "weights.safetensors", "blobs", "blobs/a..b.gguf")
    refuses(
      RelativePath::of,
      "/models/m",
      "C:/models/m",
      "C:\\models\\m",
      "\\\\server\\share\\m",
      "//server/share",
      "~/models/m",
      "../sibling/m",
      "a/../b",
      "a/./b",
      "",
      "a//b",
      "a\\..\\b",
      "a\\\\b",
      "a\\",
    )
    assertEquals("models/m", RelativePath.of("./models/m").value)
  }

  @Test
  fun anAbsolutePathIsEveryHostForm() {
    accepts(AbsolutePath::of, "/models/m", "C:/models/m", "C:\\models\\m", "\\\\server\\share\\m", "//server/share/m", "/")
    refuses(
      AbsolutePath::of,
      "///share/m",
      "models/m",
      "./models/m",
      "~/models/m",
      "/models/../x",
      "",
      "C:models/m",
      "/a//b",
      "/a\\..\\b",
      "\\\\\\share\\m",
    )
    // Sanitizing first is what makes `.//models/m` read as `/models/m`; without the strip it has no root and is refused.
    assertEquals("/models/m", AbsolutePath.of(".//models/m").value)
    // And `./models/m` becomes the relative `models/m`, which is no absolute path.
    assertEquals("path must be absolute", assertThrows(ModelError.InvalidAbsolutePath::class.java) { AbsolutePath.of("./models/m") }.message)
  }

  @Test
  fun aSha256IsSixtyFourLowercaseHex() {
    accepts(Sha256::of, "0123456789abcdef".repeat(4))
    refuses(
      Sha256::of,
      "0123456789ABCDEF" + "0123456789abcdef".repeat(3),
      "abc123",
      "g" + "0123456789abcdef".repeat(4).drop(1) + "0",
      "ab".repeat(33),
    )
  }

  /** A vault path is the route and nothing else, held as its id, and it round-trips as the one string a plan author writes. */
  @Test
  fun aVaultPathIsTheRoute() {
    for (raw in listOf("/vault/resources/vault_0195c3e2/content", "  /vault/resources/vault_0195c3e2/content  ")) {
      val path = VaultPath.of(raw)
      assertEquals("vault_0195c3e2", path.resourceId.value)
      assertEquals("/vault/resources/vault_0195c3e2/content", path.value)
      assertEquals("\"/vault/resources/vault_0195c3e2/content\"", PlanJson.encodeToString(VaultPath.Serializer, path))
      assertEquals(path, decodePlan(VaultPath.Serializer, "\"/vault/resources/vault_0195c3e2/content\""))
    }
    val path = VaultPath.of("/vault/resources/vault_a/content")
    assertSame("the id is held, not parsed again per read", path.resourceId, path.resourceId)
  }

  /** The route is judged before the id, so each refusal names what was wrong, and neither names any of a value that may be a pasted URL. */
  @Test
  fun aVaultPathRefusalNamesTheRouteOrTheIdAndNothingOfTheValue() {
    val route =
      listOf(
        "https://user:pw@mgmt.example/vault/resources/vault_0195c3e2/content",
        "/vault/resources/vault_0195c3e2",
        "/datasets/vl_spec_decode_k8",
        "file:///tmp/model.gguf",
        "/vault/resources/content",
      )
    for (raw in route) {
      val error = assertThrows(raw, ModelError.InvalidVaultPath::class.java) { VaultPath.of(raw) }
      assertEquals("a vault path is `/vault/resources/{resource_id}/content`, relative to the server", error.message)
    }
    for (raw in listOf("/vault/resources/org_secret1/content", "/vault/resources//content", "/vault/resources/vault_a?sig=secret1/content")) {
      val error = assertThrows(raw, ModelError.InvalidVaultPathResourceId::class.java) { VaultPath.of(raw) }
      assertFalse(error.message, error.message.orEmpty().contains("secret1"))
    }
  }

  /** The crate's `ClientId`: trimmed, then held to the server's `[A-Za-z0-9_-]`. */
  @Test
  fun aClientIdHoldsTheServerCharset() {
    accepts(PlanClientId::of, "ev1_0a1b2c", "macbook-pro-2", "  ev1_0a1b2c  ")
    refuses(PlanClientId::of, "", "   ", "ev1:abcd", "a/b", "a.b", "../etc", "has space", "\u200Bev1_a", "ev1_a\nb", "b\u0430")
    assertEquals("ev1_a3f8", PlanClientId.of(" ev1_a3f8 ").value)
  }

  @Test
  fun aVaultResourceIdRequiresItsPrefixAndCharset() {
    accepts(VaultResourceId::of, "vault_0195c3e2-a4f3-7b8c-9d1e-2f3a4b5c6d7e", " vault_a3f8 ")
    refuses(VaultResourceId::of, "org_a3f8c2", "0195c3e2", "vault_a/b", "")
    assertEquals("vault_a3f8", VaultResourceId.of(" vault_a3f8 ").value)
  }

  /** Each prefix is accepted, and a client id is neither. */
  @Test
  fun aPrincipalIdAcceptsExactlyTheTwoKinds() {
    accepts(VaultPrincipalId::of, "org_01936d", "user_01936d", " org_01936d ")
    refuses(VaultPrincipalId::of, "acme", "ev1_a3f8", "", "org_has space", "ORG_upper", "org_has/slash")
    assertEquals("\"org_01936d\"", PlanJson.encodeToString(VaultPrincipalId.Serializer, VaultPrincipalId.of("org_01936d")))
  }

  /**
   * A validator names its type and rule and never the value: a field of any type can be handed a pasted URL or token, as the crate's refusals know.
   */
  @Test
  fun aRefusalNamesTheRuleAndNeverTheValue() {
    val pasted = "https://user:hf_NOT_A_REAL_TOKEN@host.example/m.gguf\nFORGED"
    val refusals =
      listOf<() -> Any>(
        { HfOrg.of(pasted) },
        { HfRepoName.of(pasted) },
        { RepoSubpath.of(pasted) },
        { HfRevision.of(pasted) },
        { RelativePath.of(pasted) },
        { AbsolutePath.of(pasted) },
        { Sha256.of(pasted) },
        { BenchmarkId.of(pasted) },
        { PlanClientId.of(pasted) },
        { GitOid.of(pasted) },
        { DatasetPath.of(pasted) },
        { VaultResourceId.of(pasted) },
        { VaultPrincipalId.of(pasted) },
      )
    for (refusal in refusals) {
      val message = assertThrows(ModelError::class.java) { refusal() }.message.orEmpty()
      assertFalse(message, message.contains("hf_NOT_A_REAL_TOKEN") || message.contains("FORGED") || message.contains("host.example"))
    }
    assertEquals("\"a\\\"b\\\\c\\t\"", escapedQuoted("a\"b\\c\t"))
  }

  /** A megabyte value makes a short message: the echo stops at 64 code points, counting a surrogate pair as one, and marks the cut. */
  @Test
  fun anEchoedValueIsCappedAndTheCutMarked() {
    val huge = "a".repeat(1_000_000)
    val message = UnknownBenchmarkType(huge).message.orEmpty()
    assertTrue(message.length.toString(), message.length < 100)
    assertEquals("unknown benchmark type \"${"a".repeat(64)}\"...", message)
    assertEquals("\"${"a".repeat(64)}\"", escapedQuoted("a".repeat(64)))
    val emoji = "\uD83D\uDE00"
    assertEquals("\"${"\\u{1f600}".repeat(64)}\"", escapedQuoted(emoji.repeat(64)))
    assertEquals("\"${"\\u{1f600}".repeat(64)}\"...", escapedQuoted(emoji.repeat(65)))
    val refusal = assertThrows(SerializationException::class.java) { decodePlan(HfOrg.Serializer, "\".${"a".repeat(1_000_000)}\"") }
    assertTrue(refusal.message.orEmpty().length.toString(), refusal.message.orEmpty().length < 200)
  }

  /** The decode path runs the same rule as [HfOrg.of] and surfaces its refusal as the format's exception, the [ModelError] as its cause. */
  @Test
  fun aValidatedStringIsValidatedOnDecode() {
    assertEquals("\"LiquidAI\"", PlanJson.encodeToString(HfOrg.Serializer, HfOrg.of("LiquidAI")))
    val error = assertThrows(SerializationException::class.java) { PlanJson.decodeFromString(HfOrg.Serializer, "\".bad\"") }
    assertTrue(error.cause.toString(), error.cause is ModelError.InvalidOrg)
    assertEquals(error.cause?.message, error.message)
  }

  /** Rust's `trim` and Kotlin's disagree in both directions; [rustTrim] is Rust's, so each disagreement goes Rust's way. */
  @Test
  fun rustTrimIsRustsTrimNotKotlins() {
    for (c in '\u001C'..'\u001F') {
      assertEquals("${c}x$c", rustTrim("${c}x$c"))
      assertEquals("x", "${c}x$c".trim())
    }
    assertEquals("\u0085x\u0085", "\u0085x\u0085".trim())
    assertEquals("x", rustTrim("\u0085x\u0085"))
    val whiteSpace = listOf(0x9, 0xA, 0xB, 0xC, 0xD, 0x20, 0x85, 0xA0, 0x1680) + (0x2000..0x200A) + listOf(0x2028, 0x2029, 0x202F, 0x205F, 0x3000)
    for (code in whiteSpace) assertEquals(Integer.toHexString(code), "x", rustTrim("${code.toChar()}x${code.toChar()}"))
    assertEquals("\u200Bx", rustTrim("\u200Bx"))
  }

  @Test
  fun aCountRefusalNamesTheTypeAndTheBound() {
    assertEquals(
      "PositiveCount must be between 1 and 2147483647, got 0",
      assertThrows(ModelError.OutOfRange::class.java) { PositiveCount.of(0) }.message,
    )
    assertEquals(
      "NonNegativeCount must be between 0 and 2147483647, got 2147483648",
      assertThrows(ModelError.OutOfRange::class.java) { NonNegativeCount.of(2_147_483_648) }.message,
    )
    assertTrue(assertThrows(ModelError.OutOfRange::class.java) { PositiveSeconds.of(0uL) }.message.orEmpty().contains("PositiveSeconds"))
    assertEquals(1uL, PositiveSeconds.of(1uL).value)
    assertEquals(ULong.MAX_VALUE, PositiveSeconds.of(ULong.MAX_VALUE).value)
  }

  /**
   * Past the range `serde_json` holds an integer in, it reads the literal as a float, so serde's refusal is `invalid type: floating point`; within
   * it, `invalid value: integer`. The float's literal, of any length, is not echoed.
   */
  @Test
  fun anIntegerPastTheRangeIsRefusedInSerdesWords() {
    assertEquals("invalid type: floating point, expected a u64", refusal(StrictULong, "18446744073709551616"))
    assertEquals("invalid value: integer -1, expected a u64", refusal(StrictULong, "-1"))
    assertEquals("invalid type: floating point, expected a u64", refusal(StrictULong, "-9223372036854775809"))
    assertEquals("invalid value: integer 4294967296, expected a u32", refusal(StrictUInt, "4294967296"))
    assertEquals("invalid value: integer 9223372036854775808, expected a u32", refusal(StrictUInt, "9223372036854775808"))
    assertEquals("invalid type: floating point, expected a u32", refusal(StrictUInt, "18446744073709551616"))
    val long = refusal(StrictUInt, "1" + "0".repeat(10_000))
    assertFalse(long, long.contains("0".repeat(30)))
    assertEquals("invalid value: integer 9223372036854775808, expected a PositiveCount", refusal(PositiveCount.Serializer, "9223372036854775808"))
  }

  @OptIn(ExperimentalSerializationApi::class)
  @Test
  fun aRefusalNamesNullAndATokenThatIsNotJson() {
    assertTrue(refusal(StrictUInt, "null"), refusal(StrictUInt, "null").endsWith("got null"))
    assertTrue(refusal(StrictBoolean, "null"), refusal(StrictBoolean, "null").endsWith("got null"))
    val notJson = assertThrows(SerializationException::class.java) { PlanJson.decodeFromJsonElement(StrictUInt, JsonUnquotedLiteral("0x10")) }
    assertEquals("invalid type: expected an integer, got a token that is not JSON", notJson.message)
  }

  private fun refusal(serializer: KSerializer<*>, body: String): String =
    assertThrows("$body decoded", SerializationException::class.java) { decodePlan(serializer, body) }.message.orEmpty()

  private fun accepts(construct: (String) -> Any, vararg values: String) {
    for (value in values) construct(value)
  }

  private fun refuses(construct: (String) -> Any, vararg values: String) {
    for (value in values) assertThrows("${escapedQuoted(value)} accepted", ModelError::class.java) { construct(value) }
  }
}
