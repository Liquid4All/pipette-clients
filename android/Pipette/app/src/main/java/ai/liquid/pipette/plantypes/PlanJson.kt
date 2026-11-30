package ai.liquid.pipette.plantypes

import kotlinx.serialization.DeserializationStrategy
import kotlinx.serialization.MissingFieldException
import kotlinx.serialization.SerializationException
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonElement

/**
 * The one [Json] the plan-types mirror reads and writes with, matching how the Swift mirror's synthesized `Codable` behaves: a key the type does not
 * model is ignored on decode (the crate's serde does the same), an absent optional is left out on encode rather than written as `null`, and a field
 * with a default is written, because the crate writes it.
 *
 * Every decode and encode of a plan-types value goes through this instance, so the contract test (`ContractTest`) checks the same behavior the app
 * gets. Internal so that no caller outside this module can decode with it directly: a body goes through [decodePlan], so a refusal cannot carry the
 * body into a log.
 */
internal val PlanJson: Json = Json {
  ignoreUnknownKeys = true
  explicitNulls = false
  encodeDefaults = true
}

/**
 * `body` decoded with [PlanJson], refused as serde would refuse it and as a [SerializationException] alone, with no part of the body in the message.
 * - The body must first be JSON as `serde_json` reads it ([StrictJsonSyntax]): kotlinx's own reader takes raw control characters in strings, bare
 *   tokens that are no JSON value, escaped lone surrogates and any nesting depth, where serde refuses each. That check covers everything the tree
 *   walk of the other overload checks, so the tree parsed from the body is decoded without walking it again.
 * - kotlinx appends the input to a refusal, and quotes the refused value in others (an unknown enum variant or subclass, a map key), where serde
 *   names a line and column. Every such message is rewritten by [safeRefusal] from the text before the first quoted value, and rethrown without its
 *   cause, which holds the input too. A refusal this mirror built ([UnknownFlagField], which escapes the key it names; a validator's, which names no
 *   value) is rethrown as it is, keeping its type.
 * - kotlinx reads a JSON value of the wrong kind in some places (a class discriminator that is an object, a string serializer given an array) with an
 *   [IllegalArgumentException] or an [IndexOutOfBoundsException] rather than a refusal, so a caller catching refusals would crash instead.
 */
fun <T> decodePlan(deserializer: DeserializationStrategy<T>, body: String): T = withoutInput {
  StrictJsonSyntax.check(body)
  PlanJson.decodeFromJsonElement(deserializer, PlanJson.parseToJsonElement(body))
}

/**
 * As [decodePlan], for a body already parsed to a tree: for a caller that keeps parsed trees and decodes a value out of one, as the benchmark catalog
 * does with each entry it holds. A tree need not have come from text [StrictJsonSyntax] checked, so it is first walked by
 * [refuseWhatSerdeWouldNotParse].
 */
fun <T> decodePlan(deserializer: DeserializationStrategy<T>, element: JsonElement): T = withoutInput {
  refuseWhatSerdeWouldNotParse(element)
  PlanJson.decodeFromJsonElement(deserializer, element)
}

/**
 * A refusal this mirror built itself: an unknown flag key, which it names escaped and on purpose, or a validator's refusal, which names no value. The
 * sanitizer would cut the first at a quote the escaped key holds, and lose both types.
 *
 * A [MissingFieldException] is passed through too: kotlinx builds its message from the descriptor alone (the serial names of the absent fields and of
 * the class), never from the input, and no plan type decodes a class whose descriptor is keyed by the input (no map of classes keyed by an input
 * string exists), so every name it holds is one this mirror declares.
 */
private fun SerializationException.isOwnRefusal(): Boolean = this is UnknownFlagField || cause is ModelError || this is MissingFieldException

/**
 * Refuses a value of the wrong kind that kotlinx read with `error` rather than a refusal. The message names only the exception's class, and the stack
 * trace is the original's, so the place kotlinx stopped stays visible; the original message and cause stay out, since either can quote the input.
 */
private fun wrongKind(error: RuntimeException): Nothing =
  throw SerializationException("invalid type: a JSON value of the wrong kind (${error.javaClass.simpleName})").apply { stackTrace = error.stackTrace }

// The cause quotes the input, which is the point of dropping it; and kotlinx reads a value of the wrong kind with an IndexOutOfBoundsException.
@Suppress("SwallowedException", "TooGenericExceptionCaught")
private inline fun <T> withoutInput(block: () -> T): T =
  try {
    block()
  } catch (error: SerializationException) {
    if (error.isOwnRefusal()) throw error
    val safe = safeRefusal(error.message.orEmpty())
    if (safe == error.message) throw error else throw SerializationException(safe)
  } catch (error: ModelError) {
    // A deserializer that runs a validator outside `decodeChecked`: the same refusal `decodeChecked` would have built, which passes through as the
    // mirror's own. ModelError is an IllegalArgumentException, so without this it would read as a value of the wrong kind.
    throw SerializationException(error.message, error)
  } catch (error: IllegalArgumentException) {
    wrongKind(error)
  } catch (error: IndexOutOfBoundsException) {
    wrongKind(error)
  }

/** What kotlinx writes, before the quoted base class, when a tagged type's tag is absent or `null`. */
private const val MISSING_TAG = "Class discriminator was missing and no default serializers were registered in the polymorphic scope of "

/**
 * The kotlinx refusals that quote a value from the input, each known by the fixed text kotlinx writes just before the quote, and the message each is
 * rewritten to from the text before that marker.
 */
private val QUOTING_REFUSALS: List<Pair<String, (String) -> String>> =
  listOf(
    "Serializer for subclass " to { _ -> "unknown variant of a tagged type" },
    " does not contain element with name " to { serialName -> "$serialName does not contain an element with that name" },
    // The tree decoder takes the null branch below for a null, so this one is a number or a boolean, as a map value or a generated serializer's
    // string field.
    "String literal for value of key " to { _ -> "invalid type: expected a string, got a number or boolean" },
    "Expected string value for a non-null key " to { _ -> "invalid type: null, expected a string" },
    MISSING_TAG to { _ -> "missing field: the tag of a tagged type is absent or null" },
  )

/**
 * `message` with nothing from the input left in it, and with every character a log could misread escaped. kotlinx puts a quoted value, a hint, the
 * input excerpt or a path (which names a map key) after the first quote, line break or `" at path"`, so the message is cut there, and nothing past
 * that point is read: a value can spell any marker, the excerpt's included. When the cut is a quote that one of [QUOTING_REFUSALS] ends at, the
 * message is that refusal's rewrite instead. Applying it twice changes nothing.
 */
internal fun safeRefusal(message: String): String {
  val end = listOf(message.indexOf('\''), message.indexOf('\n'), message.indexOf(" at path")).filter { it >= 0 }.minOrNull() ?: message.length
  val head = message.substring(0, end)
  val rewritten =
    QUOTING_REFUSALS.firstNotNullOfOrNull { (marker, rewrite) ->
      if (message.getOrNull(end) == '\'' && head.endsWith(marker)) rewrite(head.removeSuffix(marker)) else null
    }
  return escapedText(rewritten ?: head)
}

/** This refusal's message with nothing from the input in it, as [safeRefusal] leaves it. */
internal fun SerializationException.messageWithoutInput(): String = safeRefusal(message.orEmpty())
