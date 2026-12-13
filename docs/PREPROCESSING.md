# HTTP preprocessing protocol

## Paper evidence and implementation assumptions

Tekerek §4 describes filtering the HTTP request to URL and payload before producing a word representation. Section 4.1 and Figs. 6–7 illustrate raw HTTP and extraction of URL and payload. Figure 8 shows variable/value processing and dictionary entries with frequencies; its examples retain encoding and form punctuation. Figure 9 shows a dictionary-based request representation and color/label annotations that do not establish an inference-time feature rule. The paper does not fully specify delimiter grammar, character decoding, empty variables, repetition, token order or dictionary scope and mapping. No label information enters the tokenizer, and later vocabulary fitting is restricted to training.

The project is a methodological reproduction on Scully CSIC 2010 Full RAW v02. The HTTP frames are reconstructed and the original wire bytes and ordering are unverified. The following rules define this project's preprocessing version 1.

## Parser

The shared HTTP/1.x framing check splits at the first CRLF/CRLF or LF/LF delimiter. It validates the request line and header field syntax, preserves repeated headers and their raw values, and returns all bytes after the delimiter as the captured body. It extracts method, version, raw target, base target, path, optional query, and content types. For a scheme-and-authority target it removes that prefix from the path field, while retaining it in the base target. It distinguishes missing query, empty query, bare parameters and empty values. It rejects malformed framing and requests larger than 65,536 bytes with explicit codes. It does not truncate, decode transfer encoding, reassemble requests, interpret Content-Length, or dispatch a request. Header fields are available from the parser for diagnostics and excluded from predictive features.

## Tokenization and output schema

- Preserve case, whitespace within captured components, raw percent escapes (including hex case and invalid escapes), plus signs, and encoded byte sequences. The normalization layer maps each byte to its same-valued Latin-1 code point, with escaping in JSON. It does not guess the source charset or perform URL decoding.
- Emit a scoped base-target token, followed by literal path-segment and slash-delimiter tokens. If a query delimiter is present, emit its token.
- Split query and body on literal ampersands and split each nonempty component on its first literal equals sign. Retain the complete pair, name and value as separate scoped tokens. Distinguish bare components, empty segments and empty values. Preserve repeated tokens in their original order. Other delimiters, including semicolons and any subsequent equals sign, stay literal within components.
- The body tokenizer is lexical and does not consult headers or method. It does not claim to parse arbitrary multipart or binary formats. This scope fits the reconstructed corpus and keeps Content-Type out of the model input.
- The primary token list has URL and payload features only. The optional future sensitivity variant prepends a scoped method token. Neither variant receives source identifiers, labels, partition metadata, filenames, headers or content-type metadata as feature arguments.

The local export has one JSONL per partition. Each row has metadata with sample ordinal, source-group ID, fixed partition, original label and reconstructed-input SHA-256. Successful rows record method, version and content-type metadata, lossless target/path/query/body fields, the token list and three token fingerprints. Failed rows retain metadata and a status/error code. Downstream vectorizers consume only the token list. Sensitive detailed rows remain under ignored local storage; public artifacts are aggregates, configuration and hashes. The approved corpus and frozen split hashes are checked before processing. The validated configuration is embedded in the preprocessing manifest. A fresh output directory prevents accidental replacement.

## Equivalence and validation

Fingerprints use SHA-256 with 8-byte length framing for each UTF-8 token. The ordered sequence, sorted multiset and sorted unique set are compared independently across every partition, including quarantine. Binary token-set equality is the closest audit for the intended binary bag-of-words prior to fitting the dictionary. Equality after OOV handling, truncation and matrix encoding remains to be verified in Phase 04. Any new overlap requires a documented decision and approval before changes to frozen evaluation are applied.

~~~powershell
$python = '.\.venv\Scripts\python.exe'
& $python -m scripts.preprocess_dataset --output artifacts/preprocessing/local/recheck
Get-Content artifacts/preprocessing/local/recheck/checksums.sha256
~~~

Compare the complete local output to the archived checksums. The tracked checksums include the four intentionally ignored JSONL files. Run comparisons against a fresh output directory; keep the versioned split untouched.

## Mandatory Phase 08 sensitivity experiment

The quarantine excluded 5.21% of the reconstructed corpus, with class-specific rates of 8.40% of normal and 0.63% of anomalous requests. The normal share dropped from 58.95% to about 56.97% in the retained population. This asymmetry can introduce selection bias. Primary metrics will describe the retained population. Likewise, group-aware assignment preserved class ratios while producing substantially different token-length distributions across partitions. These findings are properties of the present dataset and protocol.

Phase 08 must predeclare a separate grouped sensitivity protocol derived from training and validation plus eligible quarantine groups, excluding the primary independent test set and any groups equivalent to it under the finalized feature representation. Make a separate development-only evaluation partition and a disjoint quarantine evaluation fold at whole-group level. Compare method-aware and method-excluded models on common evaluation folds. Compare quarantine-excluded versus quarantine-included fit policies on the same retained evaluation fold, using only eligible quarantine groups reserved for sensitivity fitting in the inclusion condition. Evaluate the held-out ambiguous quarantine fold using frozen model and threshold choices, report coverage, per-class results and uncertainty, and describe feature groups that share inputs despite different labels. If group separation leaves insufficient support, report the limitation and the realized counts. Record any separately chosen threshold and validation policy without consulting or adapting to the frozen primary test. This experiment assesses the consequences of our preprocessing and quarantine policy; the evidence does not establish leakage in Tekerek's experiments.
