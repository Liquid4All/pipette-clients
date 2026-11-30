package ai.liquid.pipette.plantypes

import kotlinx.serialization.KSerializer
import kotlinx.serialization.Serializable

// The ids of the principals a plan can name: pipette-mgmt's `crates/pipette-plan-types/src/principal.rs`, mirrored as iOS mirrors it in
// `ios/Pipette/Pipette/PlanTypes/Principal.swift`.

private val ID_CHARSET = Regex("[A-Za-z0-9_-]+")

/** Whether the value is non-empty and holds only `[A-Za-z0-9_-]`, the server's rule for an id. */
private fun isIdCharset(value: String): Boolean = ID_CHARSET.matches(value)

/** Whether the whole value holds only `[A-Za-z0-9_-]` and starts with `prefix`: the crate's `check_prefixed_id`. */
private fun isPrefixedId(value: String, prefix: String): Boolean = isIdCharset(value) && value.startsWith(prefix)

/**
 * The id the management server assigns a client at registration: the crate's `ClientId`, renamed here because the app already has an
 * `ai.liquid.pipette.ClientId` (`ModelRef.kt`'s, held only to non-empty), and two types of one name a package apart invite the wrong import. Trimmed
 * before the check, because it rides in the `X-Client-Id` header and inside the signed payload of every authenticated request, and a padded copy
 * signs as a client the server does not know.
 */
@Serializable(with = PlanClientId.Serializer::class)
@ConsistentCopyVisibility
data class PlanClientId private constructor(override val value: String) : ValidatedString {
  override fun toString(): String = value

  companion object {
    fun of(raw: String): PlanClientId = rustTrim(raw).let { if (isIdCharset(it)) PlanClientId(it) else throw ModelError.InvalidClientId() }
  }

  object Serializer : KSerializer<PlanClientId> by validatedStringSerializer("PlanClientId", ::of)
}

/** The id of a vault resource, `vault_…`: the crate's `VaultResourceId`, trimmed and held to `[A-Za-z0-9_-]`, so it is safe as one URL segment. */
@Serializable(with = VaultResourceId.Serializer::class)
@ConsistentCopyVisibility
data class VaultResourceId private constructor(override val value: String) : ValidatedString {
  override fun toString(): String = value

  companion object {
    fun of(raw: String): VaultResourceId = sanitize(raw).let { if (validate(it)) VaultResourceId(it) else throw ModelError.InvalidVaultResourceId() }

    internal fun sanitize(raw: String): String = rustTrim(raw)

    internal fun validate(value: String): Boolean = isPrefixedId(value, "vault_")
  }

  object Serializer : KSerializer<VaultResourceId> by validatedStringSerializer("VaultResourceId", ::of)
}

/** Who a vault fetch is for, an organization (`org_…`) or an account (`user_…`): the crate's `VaultPrincipalId`, one bare string on the wire. */
@Serializable(with = VaultPrincipalId.Serializer::class)
@ConsistentCopyVisibility
data class VaultPrincipalId private constructor(override val value: String) : ValidatedString {
  override fun toString(): String = value

  companion object {
    fun of(raw: String): VaultPrincipalId =
      rustTrim(raw).let {
        if (isPrefixedId(it, "org_") || isPrefixedId(it, "user_")) VaultPrincipalId(it) else throw ModelError.InvalidVaultPrincipalId()
      }
  }

  object Serializer : KSerializer<VaultPrincipalId> by validatedStringSerializer("VaultPrincipalId", ::of)
}
