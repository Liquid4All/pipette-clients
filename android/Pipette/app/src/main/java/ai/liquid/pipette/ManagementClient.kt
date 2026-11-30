package ai.liquid.pipette

import ai.liquid.pipette.plantypes.PlanClientId
import android.net.Uri
import android.util.Log
import java.net.HttpURLConnection
import java.net.URI
import java.net.URISyntaxException
import java.net.URL
import java.security.SecureRandom
import java.time.Instant
import java.time.format.DateTimeFormatter
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.coroutines.EmptyCoroutineContext
import kotlin.coroutines.resume
import kotlin.coroutines.resumeWithException
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject

/**
 * Thrown for a non-2xx management-server response; carries the HTTP status so callers can map specific codes (e.g. a 401/403 pre-auth-key verdict on
 * registration) to friendly messages. Mirrors iOS `ManagementClientError.httpStatus`.
 *
 * The message names the status only. [responseBody] stays a property for callers that handle it deliberately, because the body is server controlled
 * text: embedding it in the message puts an unbounded, unescaped string into every log line that prints the exception.
 */
class ManagementClientException(val statusCode: Int, val responseBody: String) : IllegalStateException("Management server returned HTTP $statusCode")

// Allow room for the base64 representation of a 2 MiB logo and the JSON envelope.
private const val FAMILY_LOGO_RESPONSE_LIMIT = 4 * 1024 * 1024

@Suppress("TooManyFunctions") // one method per management-server endpoint the app calls, plus the shared request plumbing
class ManagementClient(private val secrets: Secrets) {
  data class RegistrationResult(val clientId: String, val status: String)

  /**
   * The client record returned by `GET`/`PATCH /clients/me`.
   *
   * One type for both methods because the server builds both responses from one `client_profile_response` (`pipette-mgmt/src/handlers.rs`), so a
   * second shape here could only drift from it. The `device_*` fields it also returns are omitted: this client sends them and never reads them back.
   *
   * [reindexPending] is `true` when a profile change voided the client's queue standing; see [ProfileRefreshService] for why this client does not
   * wait on it.
   *
   * The required/defaulted split is the one all three clients make: the five identifying fields are required, and the three collection-ish fields
   * default. iOS spells it in `ClientProfile.init(from:)` (`Networking/Types.swift`) as `decode` against `decodeIfPresent ?? …`, and the CLI in
   * `pipette_mgmt_client::types::ClientProfile` as bare fields against `#[serde(default)]`. `tags` and `capabilities` default to empty rather than
   * null so a caller can join them without a null check, which is what the server's own comment says they are always present for.
   *
   * The defaults are for a server that predates a field, not for this one. Every field here is non-optional in the server's `ClientProfileResponse`
   * and always serialized, so the current server omits none of them. PIP-547 asked for all eight to be defaulted, generalizing from
   * `reindex_pending`; `status` sat beside it in the same parser and was already required, and relaxing it would have put this client behind the
   * other two.
   */
  data class ClientProfile(
    val clientId: String,
    val organization: String,
    val clientDetails: String,
    val contactEmail: String,
    val status: String,
    val tags: List<String>,
    val reindexPending: Boolean,
    val capabilities: List<String>,
  )

  /**
   * Outcome of a conditional `GET` (`If-None-Match`). [body] is the raw response body on `200`, or `null` on `304` (the caller keeps its cached
   * copy); [etag] is the server's content hash to echo back as `If-None-Match` next time. Mirrors iOS `ManagementClient.ConditionalGet`.
   */
  data class ConditionalGet(val body: String?, val etag: String?)

  /**
   * Fetch the benchmark catalog (definitions only — no eval samples), ETag-conditional. The `GET /benchmarks` endpoints are public — no client id or
   * signature — so this needs no registration.
   */
  suspend fun fetchBenchmarks(serverUrl: String, ifNoneMatch: String?): ConditionalGet = conditionalGet(serverUrl, "/benchmarks", ifNoneMatch)

  /**
   * Fetch a single benchmark by id, ETag-conditional. Unlike the list, the per-id response includes the eval `samples`, so every benchmark must be
   * fetched individually to be fully hydrated. Public — no auth.
   */
  suspend fun fetchBenchmark(serverUrl: String, benchmarkId: String, ifNoneMatch: String?): ConditionalGet =
    // Percent-encode the id as a single path segment — ids come from server JSON, so an id with reserved characters must not reshape the URL path.
    conditionalGet(serverUrl, "/benchmarks/${Uri.encode(benchmarkId)}", ifNoneMatch)

  fun register(
    serverUrl: String,
    organization: String,
    contactEmail: String,
    clientDetails: String,
    publicKeyHex: String,
    profile: JSONObject,
    preauthKey: String? = null,
  ): RegistrationResult {
    val body = registerBody(organization, contactEmail, clientDetails, publicKeyHex, preauthKey, profile)
    val response = request(serverUrl, "/clients/register", "POST", null, body.toString())
    val json = JSONObject(response)
    val clientId = json.getString("client_id")
    // Validated before it persists or prints, and the normalized value is what returns: the typed rule rust-trims, so persisting the raw string
    // would store an id that signs for a client the server does not know. Bundle decode already stores the normalized form.
    val normalized =
      runCatching { PlanClientId.of(clientId).value }
        .getOrElse { throw IllegalStateException("Management server returned a registration response with an unusable client_id") }
    return RegistrationResult(clientId = normalized, status = json.getString("status"))
  }

  /**
   * `PATCH /clients/me` — refresh the device profile and capability set the planner matches jobs against. Authenticated like any other client call.
   *
   * [profile] is the request body; see [ProfileRefreshService] for which fields the server's schema accepts. `PATCH` is safe over [HttpURLConnection]
   * on Android (its implementation is OkHttp-backed, and OkHttp's method list includes `PATCH`) even though the desktop JVM's own implementation
   * rejects it.
   */
  fun updateMe(serverUrl: String, clientId: String, profile: JSONObject): ClientProfile =
    clientProfile(request(serverUrl, "/clients/me", "PATCH", clientId, profile.toString()))

  /**
   * `GET /clients/me` — the live profile the server holds for this device, which is what `verb=auth-me` reports. Authenticated like any other client
   * call, so [request] signs it and it needs both halves of the identity.
   */
  fun fetchMe(serverUrl: String, clientId: String): ClientProfile =
    // A few hundred bytes of profile, and `verb=auth-me` waits on it from a synchronous `onCreate`. The submission budget would let a server that
    // accepts the connection and then stalls hold a fleet script for two minutes per device.
    clientProfile(request(serverUrl, "/clients/me", "GET", clientId, null, readTimeoutMs = 15_000))

  /**
   * `GET /clients/me/descriptor-catalog` — the catalog short list for this device, as the raw response body. [ModelShortList] parses it and caches it
   * as received. Signed like the other `/clients/me` calls.
   */
  fun fetchDescriptorCatalog(serverUrl: String, clientId: String): String =
    request(serverUrl, "/clients/me/descriptor-catalog", "GET", clientId, null, readTimeoutMs = 30_000)

  /**
   * Fetch the `logo_uri` for [sha256] from `GET /clients/me/descriptor-catalog/family-logos/{sha256}`. The response contains inline image data or an
   * address under `https://pipette.liquid.ai/logos/`.
   */
  fun fetchFamilyLogoUri(serverUrl: String, clientId: String, sha256: String): String =
    JSONObject(
        request(
          serverUrl,
          "/clients/me/descriptor-catalog/family-logos/$sha256",
          "GET",
          clientId,
          null,
          readTimeoutMs = 15_000,
          responseLimit = FAMILY_LOGO_RESPONSE_LIMIT,
        )
      )
      .getString("logo_uri")

  /** The `/clients/me` response body, from whichever method returned it. */
  private fun clientProfile(response: String): ClientProfile {
    val json = JSONObject(response)
    return ClientProfile(
      clientId = json.getString("client_id"),
      organization = json.getString("organization"),
      clientDetails = json.getString("client_details"),
      contactEmail = json.getString("contact_email"),
      status = json.getString("status"),
      // Defaulted rather than required so an older server that predates one of these still parses. The five above are required, which is the split
      // both other clients make; see the note on [ClientProfile] for where each spells it.
      tags = json.optStringList("tags"),
      reindexPending = json.optBoolean("reindex_pending", false),
      capabilities = json.optStringList("capabilities"),
    )
  }

  fun submitResult(serverUrl: String, clientId: String, payloadJson: String): String =
    request(serverUrl, "/benchmarks", "POST", clientId, payloadJson)

  fun submitResultBatch(serverUrl: String, clientId: String, payloads: JSONArray): String {
    val body = JSONObject().put("submissions", payloads)
    return request(serverUrl, "/benchmarks/batch", "POST", clientId, body.toString())
  }

  /**
   * @param readTimeoutMs how long to wait for the response body. The default suits a submission, which uploads a payload and then waits on the server
   *   to store it. A caller whose response is a short record passes a smaller budget, because a server that accepts the connection and then does not
   *   answer imposes this whole wait on it.
   */
  private fun request(
    serverUrl: String,
    path: String,
    method: String,
    clientId: String?,
    body: String?,
    readTimeoutMs: Int = 120_000,
    responseLimit: Int? = null,
  ): String {
    val url = URL(endpoint(serverUrl, path))
    val connection = url.openConnection() as HttpURLConnection
    connection.requestMethod = method
    // The `v1` signature covers the request target, so a followed redirect would present a signature over the pre-redirect target and earn a 401 —
    // and OkHttp forwards custom headers, `X-Signature` included, to the redirect host. Surface the 3xx instead.
    connection.instanceFollowRedirects = false
    connection.connectTimeout = 15_000
    connection.readTimeout = readTimeoutMs
    connection.setRequestProperty("Accept", "application/json")
    connection.setRequestProperty("User-Agent", "pipette-android")
    if (clientId != null) {
      val timestamp = DateTimeFormatter.ISO_INSTANT.format(Instant.now())
      val nonce = generateNonce()
      connection.setRequestProperty("X-Client-Id", clientId)
      connection.setRequestProperty("X-Timestamp", timestamp)
      connection.setRequestProperty("X-Nonce", nonce)
      connection.setRequestProperty("X-Signature", secrets.sign(signedPayload(method, url.requestTarget(), timestamp, clientId, nonce)))
    }
    if (body != null) {
      connection.doOutput = true
      connection.setRequestProperty("Content-Type", "application/json")
      connection.outputStream.use { it.write(body.toByteArray(Charsets.UTF_8)) }
    }

    val status = connection.responseCode
    val success = status >= HttpURLConnection.HTTP_OK && status < HttpURLConnection.HTTP_MULT_CHOICE
    val stream = if (success) connection.inputStream else connection.errorStream
    val text =
      try {
        if (responseLimit == null) {
          stream?.bufferedReader()?.use { it.readText() }.orEmpty()
        } else {
          stream?.use { HttpResponseBody.read(it, responseLimit).toString(Charsets.UTF_8) }.orEmpty()
        }
      } catch (error: HttpResponseBody.TooLarge) {
        if (success) throw error
        ""
      }
    if (!success) {
      throw ManagementClientException(status, text)
    }
    return text
  }

  /**
   * Unauthenticated `GET` that honors `If-None-Match`: sends the last-seen [ifNoneMatch] etag, and a `304` returns a [ConditionalGet] with a null
   * body so the caller keeps its cached copy. Used for the public `/benchmarks` endpoints. Kept separate from [request] because that helper treats a
   * `304` as a non-success status and throws.
   *
   * The blocking read runs on the caller's thread; cancelling the coroutine disconnects the connection, which is what actually interrupts a blocked
   * socket read (thread interruption does not). A failure after cancellation is dropped with the coroutine.
   */
  @Suppress("TooGenericExceptionCaught")
  private suspend fun conditionalGet(serverUrl: String, path: String, ifNoneMatch: String?): ConditionalGet =
    withContext(Dispatchers.IO) {
      val url = URL(endpoint(serverUrl, path))
      suspendCancellableCoroutine { continuation ->
        if (!continuation.isActive) return@suspendCancellableCoroutine
        val cancelled = AtomicBoolean(false)
        var connection: HttpURLConnection? = null
        try {
          val opened = url.openConnection() as HttpURLConnection
          connection = opened
          continuation.invokeOnCancellation {
            cancelled.set(true)
            Dispatchers.IO.dispatch(EmptyCoroutineContext) { runCatching { opened.disconnect() } }
          }
          if (cancelled.get() || !continuation.isActive) {
            runCatching { opened.disconnect() }
            return@suspendCancellableCoroutine
          }
          val result = executeConditionalGet(opened, ifNoneMatch, cancelled)
          if (continuation.isActive) continuation.resume(result)
        } catch (error: Exception) {
          connection?.let { runCatching { it.disconnect() } }
          if (continuation.isActive) continuation.resumeWithException(error)
        }
      }
    }
}

/**
 * A `[String]` field as a list, empty when the key is absent.
 *
 * Blank elements are dropped: these lists are comma-joined into a `verb=auth-me` line, where an empty element reads as `tags=a,,b` and a consumer
 * splitting on the comma sees a tag whose name is the empty string.
 */
private fun JSONObject.optStringList(name: String): List<String> {
  val array = optJSONArray(name) ?: return emptyList()
  return (0 until array.length()).mapNotNull { array.optString(it).takeIf(String::isNotBlank) }
}

/**
 * The `POST /clients/register` body. It carries [profile], the same device fields and capability flags as the profile refresh
 * ([ProfileRefreshService.profileUpdateBody]). The server derives flags such as `os:` and `chip:` from the device fields. The descriptor catalog uses
 * these flags and the capabilities to select models. With the full profile, the short list can offer models on the first fetch after registration.
 */
internal fun registerBody(
  organization: String,
  contactEmail: String,
  clientDetails: String,
  publicKeyHex: String,
  preauthKey: String?,
  profile: JSONObject,
): JSONObject {
  val body =
    JSONObject()
      .put("public_key", publicKeyHex)
      .put("organization", organization)
      .put("contact_email", contactEmail)
      .put("client_details", clientDetails)
  profile.keys().forEach { key -> body.put(key, profile.get(key)) }
  // Optional pre-auth key (`client_preauth_{key_id}.{secret}`): a valid one makes the server
  // auto-approve this registration instead of leaving it pending manual approval. Omitted when
  // blank. The server renamed the field from `preauth_key`, which it still reads as an alias;
  // both names in one body are a 400. The token itself may carry either prefix.
  if (!preauthKey.isNullOrBlank()) body.put("client_preauth_key", preauthKey)
  return body
}

/**
 * The `v1` signed payload: six newline-separated fields — scheme tag, method, request target, timestamp, client id, nonce (mgmt `authentication.md`
 * §2.1). Binding the method and target scopes a signature to that method and target; the nonce makes it single-use, so a captured signature cannot be
 * replayed inside the freshness window. The request body is still not covered.
 */
internal fun signedPayload(method: String, pathAndQuery: String, timestamp: String, clientId: String, nonce: String): String =
  "v1\n$method\n$pathAndQuery\n$timestamp\n$clientId\n$nonce"

/** Shared because [SecureRandom] is thread-safe and reseeding per request buys nothing. */
private val nonceRandom = SecureRandom()

/** 128 bits: enough that a collision across the fleet stays negligible without the client tracking what it has already sent. */
private const val NONCE_BYTES = 16

/**
 * A fresh per-request nonce: 16 CSPRNG bytes, lowercase hex.
 *
 * Hex rather than an arbitrary byte string on purpose. The nonce is a field in a newline-delimited payload, so a value carrying a newline could forge
 * a field boundary and make two different requests hash to one payload; hex cannot. It also satisfies the server's non-empty and valid-UTF-8 rules by
 * construction. 128 bits makes a collision across the fleet negligible, so the server's replay cache can reject a repeat without the client
 * coordinating.
 */
internal fun generateNonce(): String {
  val bytes = ByteArray(NONCE_BYTES)
  nonceRandom.nextBytes(bytes)
  return bytes.joinToString("") { "%02x".format(it) }
}

/**
 * Name the failing part of a URL [URI] refused: a value with an authority whose path the parser rejects carries an illegal character there, and
 * calling that a missing host sends the operator to fix the wrong segment.
 */
private fun unparsableUrlRefusal(trimmed: String): String =
  when {
    !trimmed.startsWith("http", ignoreCase = true) -> "server_url is not a usable URL"
    trimmed.substringAfter("://", "").substringBefore('/').isBlank() -> "server_url must name a host"
    else -> "server_url contains characters a URL cannot carry"
  }

private const val MAX_PORT = 65_535

private fun hasOutOfRangePort(parsed: URI): Boolean {
  val authority = parsed.rawAuthority
  val colon = authority?.lastIndexOf(':') ?: -1
  return when {
    parsed.port != -1 -> parsed.port !in 1..MAX_PORT
    authority == null || colon <= 0 || colon < authority.lastIndexOf(']') -> false
    else -> {
      val portText = authority.substring(colon + 1)
      portText.isEmpty() || (portText.all(Char::isDigit) && portText.toIntOrNull()?.let { it in 1..MAX_PORT } != true)
    }
  }
}

/**
 * Why [serverUrl] cannot be a management server base, or null when it can. Names the rule only, never the value: a URL shaped value can carry a
 * credential in its userinfo, and every part of it stays out of refusal text for that reason.
 *
 * The one check every boundary shares: the headless parser refuses with it as a usage error, [endpoint] refuses with it before any request, and the
 * identity bundle refuses with it at import. Parsing rather than prefix matching, so an empty host, a query, a fragment, and userinfo all refuse here
 * instead of reaching the wire. The scheme match is case-insensitive, as URI schemes are.
 */
@Suppress("SwallowedException") // converted to refusal text; the parser exception must not quote the value it refused
internal fun serverUrlRefusal(serverUrl: String): String? {
  val trimmed = serverUrl.trim().trimEnd('/')
  val parsed =
    try {
      URI(trimmed)
    } catch (error: URISyntaxException) {
      return unparsableUrlRefusal(trimmed)
    }
  val scheme = parsed.scheme?.lowercase()
  return when {
    scheme != "http" && scheme != "https" -> "server_url must use http or https"
    parsed.userInfo != null -> "server_url must not carry userinfo"
    hasOutOfRangePort(parsed) -> "server_url port must be between 1 and 65535"
    parsed.host.isNullOrBlank() -> "server_url must name a host"
    parsed.query != null || parsed.fragment != null -> "server_url must not carry a query or fragment"
    // The two checks [endpoint] applies, folded in so no boundary accepts a value the wire later refuses: printable ASCII only, and no dot
    // segment in the path.
    !trimmed.all { it in '!'..'~' } -> "server_url must be printable ASCII"
    (parsed.path ?: "").split('/').any { it == "." || it == ".." } -> "server_url must not carry dot segments"
    else -> null
  }
}

/**
 * Assemble an absolute endpoint URL, rejecting any server URL that would not reach the wire verbatim.
 *
 * [HttpURLConnection] is OkHttp-backed and canonicalizes the target it sends, percent-encoding characters that are not legal in a URL and resolving
 * `.`/`..` segments, while [requestTarget] reads the path back off the parsed URL as written. A server URL needing either rewrite would sign one
 * target and transmit another, 401ing every authenticated request, so it fails here instead. Three complementary guards cover what OkHttp rewrites:
 * printable-ASCII catches spaces, control characters, and non-ASCII ([URI] permits non-ASCII by documented deviation from RFC 2396, so it cannot);
 * [URI] catches the remaining illegal punctuation (`<`, `>`, `{`, `}`, `|`, `\`, `^`, `"`); and the dot-segment check inspects the path segments
 * (`parsed.path`), which `java.net.URI` decodes before returning.
 */
internal fun endpoint(serverUrl: String, path: String): String {
  val trimmed = serverUrl.trim().trimEnd('/')
  require(serverUrlRefusal(trimmed) == null) { "Invalid management server URL" }
  val endpoint = trimmed + path
  // `'!'..'~'` is printable ASCII minus the space, the only characters that survive to the wire unescaped.
  require(endpoint.all { it in '!'..'~' }) { "Invalid management server URL" }
  val parsed =
    try {
      URI(endpoint)
    } catch (error: URISyntaxException) {
      throw IllegalArgumentException("Invalid management server URL", error)
    }
  require((parsed.path ?: "").split('/').none { it == "." || it == ".." }) { "Invalid management server URL" }
  return endpoint
}

/**
 * The request target the server signs over: this URL's path plus its query. Taken off the parsed URL rather than the endpoint path, so it carries any
 * path prefix the configured server URL contributes — the server verifies against the target it received.
 */
internal fun URL.requestTarget(): String = if (query == null) path else "$path?$query"

/**
 * Serializes identity writes process wide: registration promotes a pending key while reset deletes and imports stage, and two writers interleaving
 * those steps orphan server identities. Headless dispatched acts and the setup flow share this lock.
 */
internal object IdentityWriteLock

class RegistrationService(
  private val storage: LocalStorage,
  private val secrets: Secrets,
  private val client: ManagementClient,
  /** The device fields and capability flags to register with. See [registerBody]. */
  private val profile: (DeviceLabels) -> JSONObject,
  private val analytics: Analytics = NoOpAnalytics,
) {
  fun register(
    serverUrl: String,
    organization: String,
    contactEmail: String,
    preauthKey: String? = null,
    clerkUserId: String? = null,
    clerkSessionId: String? = null,
    clerkPrimaryEmail: String? = null,
    clientDetails: String = DeviceInfo.modelName(),
    labels: DeviceLabels? = null,
  ): ManagementClient.RegistrationResult =
    synchronized(IdentityWriteLock) {
      registerLocked(serverUrl, organization, contactEmail, preauthKey, clerkUserId, clerkSessionId, clerkPrimaryEmail, clientDetails, labels)
    }

  @Suppress("LongParameterList") // mirrors register; splitting would scatter one locked operation
  private fun registerLocked(
    serverUrl: String,
    organization: String,
    contactEmail: String,
    preauthKey: String?,
    clerkUserId: String?,
    clerkSessionId: String?,
    clerkPrimaryEmail: String?,
    clientDetails: String,
    labels: DeviceLabels? = null,
  ): ManagementClient.RegistrationResult {
    // Rechecked under the lock, inside the dispatched work: a snapshot taken at gather time cannot see a registration that landed while queued.
    check(!secrets.hasPrivateKey() && !storage.isRegistered()) { "This device is already registered" }
    val storedLabels =
      if (labels == null) runCatchingNonError { storage.loadDeviceLabels() }.getOrDefault(DeviceLabels()) else storage.loadDeviceLabels()
    val effectiveLabels =
      if (labels == null) storedLabels
      else
        DeviceLabels(
          deviceName = labels.deviceName ?: storedLabels.deviceName,
          deviceFormFactor = labels.deviceFormFactor ?: storedLabels.deviceFormFactor,
        )
    val publicKeyHex = secrets.generatePendingSigningKeyPair()
    val result =
      try {
        client.register(
          serverUrl = serverUrl,
          organization = organization,
          contactEmail = contactEmail,
          clientDetails = clientDetails,
          publicKeyHex = publicKeyHex,
          profile = profile(effectiveLabels),
          preauthKey = preauthKey,
        )
      } catch (error: Throwable) {
        secrets.deletePendingPrivateKey()
        // Coarse error kind only: a registration failure message can embed the server URL
        // and the contact email, neither of which belongs in analytics.
        analytics.capture(AnalyticsEvents.DEVICE_REGISTRATION_FAILED, mapOf(AnalyticsEvents.ERROR_KIND to AnalyticsEvents.errorKind(error)))
        throw error
      }

    if (!secrets.promotePendingPrivateKey()) {
      secrets.deletePendingPrivateKey()
      // Instrumented like the network failure above. The server accepted this device, but without a
      // usable key it can never sign a request, so leaving it uncaptured would drop the device from
      // the funnel entirely (no `device_registered`, no failure), reading as a user who wandered off
      // rather than a Keystore fault. Same reason iOS captures on its keychain-save failure.
      val error = IllegalStateException("Failed to save private key")
      analytics.capture(AnalyticsEvents.DEVICE_REGISTRATION_FAILED, mapOf(AnalyticsEvents.ERROR_KIND to AnalyticsEvents.errorKind(error)))
      throw error
    }

    // Link the Clerk identity locally at registration time (Clerk is never sent
    // to the mgmt server: registration is Ed25519-signed, identical to iOS).
    val base =
      RegistrationData(
        clientId = result.clientId,
        status = result.status,
        serverUrl = serverUrl,
        organization = organization,
        contactEmail = contactEmail,
        registeredAt = DateFormats.isoNow(),
      )
    val data =
      if (clerkUserId != null) {
        base.withClerkLink(clerkUserId, clerkSessionId, clerkPrimaryEmail)
      } else {
        base
      }
    storage.saveRegistration(data)
    Log.i("Registration", "client registered: clientId=${result.clientId} status=${result.status}")
    // Labels merge here, under the same lock and thread as the identity write: merged in the caller, the write and the registration were
    // separate lock holds with a reset or import free to land between them.
    // Contained: the identity has landed, so an unreadable label file must not report the registration as failed.
    if (labels != null) {
      // Wholly contained, reads and writes: nothing after the identity lands may report the registration as failed.
      runCatchingNonError { storage.saveDeviceLabels(effectiveLabels) }
    }
    // From here on every event attributes to the server-assigned device id. Deliberately no
    // email / organization / Clerk identity: the management server already holds those, and
    // PostHog has no need for them.
    analytics.identify(result.clientId)
    analytics.capture(AnalyticsEvents.DEVICE_REGISTERED, mapOf(AnalyticsEvents.STATUS to result.status))
    return result
  }
}

private const val CONNECT_TIMEOUT_MS = 15_000
private const val READ_TIMEOUT_MS = 120_000

private fun executeConditionalGet(connection: HttpURLConnection, ifNoneMatch: String?, cancelled: AtomicBoolean): ManagementClient.ConditionalGet {
  connection.requestMethod = "GET"
  connection.connectTimeout = CONNECT_TIMEOUT_MS
  connection.readTimeout = READ_TIMEOUT_MS
  connection.setRequestProperty("Accept", "application/json")
  connection.setRequestProperty("User-Agent", "pipette-android")
  if (ifNoneMatch != null) connection.setRequestProperty("If-None-Match", ifNoneMatch)
  if (cancelled.get()) throw CancellationException("Request cancelled")

  val status = connection.responseCode
  val etag = connection.getHeaderField("ETag")
  if (status == HttpURLConnection.HTTP_NOT_MODIFIED) return ManagementClient.ConditionalGet(body = null, etag = etag)

  val stream =
    if (status >= HttpURLConnection.HTTP_OK && status < HttpURLConnection.HTTP_MULT_CHOICE) connection.inputStream else connection.errorStream
  val text = stream?.bufferedReader()?.use { it.readText() } ?: ""
  if (status < HttpURLConnection.HTTP_OK || status >= HttpURLConnection.HTTP_MULT_CHOICE) {
    throw ManagementClientException(status, text)
  }
  return ManagementClient.ConditionalGet(body = text, etag = etag)
}
