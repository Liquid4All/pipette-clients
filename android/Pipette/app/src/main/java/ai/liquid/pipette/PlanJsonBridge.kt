package ai.liquid.pipette

import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import org.json.JSONArray
import org.json.JSONObject

// The crossing between the two JSON libraries the submission path holds: kotlinx, which the plan-types mirror encodes with, and `org.json`, which
// `payload.json` is still written with. Values only; neither direction decides a key or a shape.

/**
 * A mirror-encoded value as the `org.json` value `payload.json` is written with: an object field for field, a string as a string, a number as a
 * `Long` when it is integral (a `BigInteger` past that) and a `Double` otherwise. For the payload's object-valued and scalar fields, which ride the
 * `JSONObject` itself rather than being a string inside it.
 */
internal fun JsonElement.toOrgJson(): Any =
  when (this) {
    is JsonObject -> JSONObject().also { obj -> forEach { (key, value) -> obj.put(key, value.toOrgJson()) } }
    is JsonArray -> JSONArray().also { array -> forEach { array.put(it.toOrgJson()) } }
    is JsonNull -> JSONObject.NULL
    is JsonPrimitive -> if (isString) content else literalValue(content)
  }

private fun literalValue(content: String): Any =
  when (content) {
    "true" -> true
    "false" -> false
    else -> content.toLongOrNull() ?: content.toBigIntegerOrNull() ?: content.toDouble()
  }

/**
 * An `org.json` value as a [JsonElement], for an app-local knob set the mirror cannot hold. Numbers keep their kind (an `Int` stays an integer, a
 * `Double` a float), which is what `canonicalJson` renders them by.
 */
internal fun jsonElementOf(value: Any?): JsonElement =
  when (value) {
    null,
    JSONObject.NULL -> JsonNull
    is JSONObject -> JsonObject(value.keys().asSequence().associateWith { jsonElementOf(value.get(it)) })
    is JSONArray -> JsonArray((0 until value.length()).map { jsonElementOf(value.get(it)) })
    is Boolean -> JsonPrimitive(value)
    is Number -> JsonPrimitive(value)
    else -> JsonPrimitive(value.toString())
  }
