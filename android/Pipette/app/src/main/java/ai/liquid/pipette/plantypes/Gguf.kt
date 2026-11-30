package ai.liquid.pipette.plantypes

// The GGUF models: pipette-mgmt's `crates/pipette-plan-types/src/model/gguf.rs`, mirrored as iOS mirrors it in
// `ios/Pipette/Pipette/PlanTypes/Model/Gguf.swift`. Each is one source union and the model over it; the crate's `GgufVision*Files` structs are
// folded into the source arms. `gguf_vision_speculative` is not here: the Android llama.cpp engine loads one model and has no drafter, so a plan
// that names one is refused at parse time rather than stranded at load time.

/**
 * Where a single-file gguf lives, by `source`: the crate's `GgufTextSource`, all five arms.
 *
 * [HuggingFace] and [VaultUrl] are what a plan authors and what this client fetches; mgmt writes [VaultUrl] for a gated model it imported into its
 * vault. [RelativeFile] is the store form a manifest records and [AbsoluteFile] the bound form. [Url] decodes so a body meant for the CLI is readable
 * here; running it is a separate question.
 */
sealed interface GgufTextSource {
  data class HuggingFace(val repo: HfRepo, val path: RepoSubpath, val sha256: Sha256? = null) : GgufTextSource

  /** Wire: `relative_file`. Portable, entry-relative. */
  data class RelativeFile(val path: RelativePath) : GgufTextSource

  /** Wire: `absolute_file`. A host path after bind. */
  data class AbsoluteFile(val path: AbsolutePath) : GgufTextSource

  data class Url(val url: ResourceUrl, val sha256: Sha256? = null) : GgufTextSource

  /** Wire: `vault_url`. Its own arm, not a flag on [Url]: the client fetches it from the registered mgmt with a signed request. */
  data class VaultUrl(
    val url: VaultPath,
    val sha256: Sha256? = null,
    val principalId: VaultPrincipalId,
    val customLabel: CustomLabel = CustomLabel.NONE,
  ) : GgufTextSource

  /** `<org>/<repo>[@<revision>]:<path>` for an HF file, else the path, the URL or the vault path: the crate's `reference()`. */
  val reference: String
    get() =
      when (this) {
        is HuggingFace -> "${repo.reference}:$path"
        is RelativeFile -> path.value
        is AbsoluteFile -> path.value
        is Url -> url.value
        is VaultUrl -> url.value
      }

  /** The access token for this source, if any: the crate's `auth_token()`. Only the HuggingFace arm can carry one. */
  val authToken: AuthToken?
    get() = (this as? HuggingFace)?.repo?.authToken

  val withoutAuthToken: GgufTextSource
    get() = if (this is HuggingFace) copy(repo = repo.withoutAuthToken) else this

  val withoutCustomLabel: GgufTextSource
    get() = if (this is VaultUrl) copy(customLabel = CustomLabel.NONE) else this

  companion object {
    /** The reader of each `source` tag this model has an arm for: the one dispatch table, so [TAGS] is what [read] accepts. */
    private val READERS: Map<String, (WireFields) -> GgufTextSource> =
      mapOf(
        SourceTag.HUGGINGFACE to
          { fields ->
            HuggingFace(fields.hfRepo(), fields.required("path", RepoSubpath.Serializer), fields.optional("sha256", Sha256.Serializer))
          },
        SourceTag.RELATIVE_FILE to { fields -> RelativeFile(fields.required("path", RelativePath.Serializer)) },
        SourceTag.ABSOLUTE_FILE to { fields -> AbsoluteFile(fields.required("path", AbsolutePath.Serializer)) },
        SourceTag.URL to { fields -> Url(fields.required("url", ResourceUrl.Serializer), fields.optional("sha256", Sha256.Serializer)) },
        SourceTag.VAULT_URL to
          { fields ->
            VaultUrl(
              fields.required("url", VaultPath.Serializer),
              fields.optional("sha256", Sha256.Serializer),
              fields.principalId(),
              fields.customLabel(),
            )
          },
      )

    /** Every `source` tag [read] accepts, for the contract test's variant check. */
    internal val TAGS: Set<String>
      get() = READERS.keys

    /**
     * The arm `fields`' `source` tag names, or null for a tag this model has no arm for. The tag is a bare string: an integer variant index, which
     * serde reads on buffered content, is refused (see [Model]).
     */
    internal fun read(fields: WireFields): GgufTextSource? = READERS[fields.tag(SourceTag.KEY)]?.invoke(fields)
  }
}

/** Writes this source's `source` tag and fields beside the model's `type`, as the crate's flattened, internally tagged enum does. */
internal fun GgufTextSource.write(out: WireWriter) {
  when (this) {
    is GgufTextSource.HuggingFace -> {
      out.hfRepo(repo)
      out.put("path", path)
      out.put("sha256", sha256)
    }
    is GgufTextSource.RelativeFile -> out.tagged(SourceTag.RELATIVE_FILE).put("path", path)
    is GgufTextSource.AbsoluteFile -> out.tagged(SourceTag.ABSOLUTE_FILE).put("path", path)
    is GgufTextSource.Url -> out.tagged(SourceTag.URL).put("url", url).put("sha256", sha256)
    is GgufTextSource.VaultUrl -> out.tagged(SourceTag.VAULT_URL).put("url", url).put("sha256", sha256).vault(principalId, customLabel)
  }
}

/**
 * A single-file GGUF text model (llama.cpp): the crate's `GgufText`. One field, as in the crate: a model is its source, and its flags are the cell's.
 */
data class GgufText(val source: GgufTextSource) : Model {
  override fun toString(): String = source.reference
}

/**
 * Where a VL gguf's two files live, by `source`: the crate's `GgufVisionSource`, all five arms. The weights and the projector are always named
 * independently, which is why a store form records both; the fetching arms carry a digest per file.
 */
sealed interface GgufVisionSource {
  data class HuggingFace(
    val repo: HfRepo,
    val model: RepoSubpath,
    val modelSha256: Sha256? = null,
    val mmproj: RepoSubpath,
    val mmprojSha256: Sha256? = null,
  ) : GgufVisionSource

  /** Wire: `relative_files`. */
  data class RelativeFiles(val model: RelativePath, val mmproj: RelativePath) : GgufVisionSource

  /** Wire: `absolute_files`. */
  data class AbsoluteFiles(val model: AbsolutePath, val mmproj: AbsolutePath) : GgufVisionSource

  data class Url(val model: ResourceUrl, val modelSha256: Sha256? = null, val mmproj: ResourceUrl, val mmprojSha256: Sha256? = null) :
    GgufVisionSource

  /** Wire: `vault_url`. Both files are vault resources served to one principal, under the one `custom_label` their records share. */
  data class VaultUrl(
    val model: VaultPath,
    val modelSha256: Sha256? = null,
    val mmproj: VaultPath,
    val mmprojSha256: Sha256? = null,
    val principalId: VaultPrincipalId,
    val customLabel: CustomLabel = CustomLabel.NONE,
  ) : GgufVisionSource

  val authToken: AuthToken?
    get() = (this as? HuggingFace)?.repo?.authToken

  val withoutAuthToken: GgufVisionSource
    get() = if (this is HuggingFace) copy(repo = repo.withoutAuthToken) else this

  val withoutCustomLabel: GgufVisionSource
    get() = if (this is VaultUrl) copy(customLabel = CustomLabel.NONE) else this

  companion object {
    /** The reader of each `source` tag this model has an arm for: the one dispatch table, so [TAGS] is what [read] accepts. */
    private val READERS: Map<String, (WireFields) -> GgufVisionSource> =
      mapOf(
        SourceTag.HUGGINGFACE to
          { fields ->
            HuggingFace(
              fields.hfRepo(),
              fields.required("model", RepoSubpath.Serializer),
              fields.optional("model_sha256", Sha256.Serializer),
              fields.required("mmproj", RepoSubpath.Serializer),
              fields.optional("mmproj_sha256", Sha256.Serializer),
            )
          },
        SourceTag.RELATIVE_FILES to
          { fields ->
            RelativeFiles(fields.required("model", RelativePath.Serializer), fields.required("mmproj", RelativePath.Serializer))
          },
        SourceTag.ABSOLUTE_FILES to
          { fields ->
            AbsoluteFiles(fields.required("model", AbsolutePath.Serializer), fields.required("mmproj", AbsolutePath.Serializer))
          },
        SourceTag.URL to
          { fields ->
            Url(
              fields.required("model", ResourceUrl.Serializer),
              fields.optional("model_sha256", Sha256.Serializer),
              fields.required("mmproj", ResourceUrl.Serializer),
              fields.optional("mmproj_sha256", Sha256.Serializer),
            )
          },
        SourceTag.VAULT_URL to
          { fields ->
            VaultUrl(
              fields.required("model", VaultPath.Serializer),
              fields.optional("model_sha256", Sha256.Serializer),
              fields.required("mmproj", VaultPath.Serializer),
              fields.optional("mmproj_sha256", Sha256.Serializer),
              fields.principalId(),
              fields.customLabel(),
            )
          },
      )

    /** Every `source` tag [read] accepts, for the contract test's variant check. */
    internal val TAGS: Set<String>
      get() = READERS.keys

    /**
     * The arm `fields`' `source` tag names, or null for a tag this model has no arm for. The tag is a bare string: an integer variant index, which
     * serde reads on buffered content, is refused (see [Model]).
     */
    internal fun read(fields: WireFields): GgufVisionSource? = READERS[fields.tag(SourceTag.KEY)]?.invoke(fields)
  }
}

/** Writes this source's `source` tag and fields beside the model's `type`, as the crate's flattened, internally tagged enum does. */
internal fun GgufVisionSource.write(out: WireWriter) {
  when (this) {
    is GgufVisionSource.HuggingFace -> {
      out.hfRepo(repo)
      out.put("model", model).put("model_sha256", modelSha256).put("mmproj", mmproj).put("mmproj_sha256", mmprojSha256)
    }
    is GgufVisionSource.RelativeFiles -> out.tagged(SourceTag.RELATIVE_FILES).put("model", model).put("mmproj", mmproj)
    is GgufVisionSource.AbsoluteFiles -> out.tagged(SourceTag.ABSOLUTE_FILES).put("model", model).put("mmproj", mmproj)
    is GgufVisionSource.Url ->
      out.tagged(SourceTag.URL).put("model", model).put("model_sha256", modelSha256).put("mmproj", mmproj).put("mmproj_sha256", mmprojSha256)
    is GgufVisionSource.VaultUrl ->
      out
        .tagged(SourceTag.VAULT_URL)
        .put("model", model)
        .put("model_sha256", modelSha256)
        .put("mmproj", mmproj)
        .put("mmproj_sha256", mmprojSha256)
        .vault(principalId, customLabel)
  }
}

/** A VL GGUF model, main weights plus a projector file: the crate's `GgufVision`. */
data class GgufVision(val source: GgufVisionSource) : Model {
  /** One identity for both files, `{weights}+{projector}`: the crate's `Display`. Each half is `<repo-ref>:<path>` for HF, else the path or URL. */
  override fun toString(): String =
    when (source) {
      is GgufVisionSource.HuggingFace -> "${source.repo.reference}:${source.model}+${source.repo.reference}:${source.mmproj}"
      is GgufVisionSource.RelativeFiles -> "${source.model}+${source.mmproj}"
      is GgufVisionSource.AbsoluteFiles -> "${source.model}+${source.mmproj}"
      is GgufVisionSource.Url -> "${source.model}+${source.mmproj}"
      is GgufVisionSource.VaultUrl -> "${source.model}+${source.mmproj}"
    }
}
