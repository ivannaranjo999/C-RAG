/*
 * src/mini_rag.h - the interface you implement in src/mini_rag.c.
 * The tests in tests/test_mini_rag.c only use what is declared here.
 * See pseudocode.md for the algorithm behind each function.
 */
#ifndef MINI_RAG_H
#define MINI_RAG_H

#include <stddef.h>

#define RAG_MAX_WORD   32    /* max token length including '\0' (31 chars) */
#define RAG_MAX_VOCAB  4096  /* max distinct words in the index            */
#define RAG_MAX_DOCS   256   /* max documents in the index                 */

/* ---------- Text helpers ---------- */

/* 1 if word is in the stopword list (see pseudocode.md), else 0. */
int rag_is_stopword(const char *word);

/* Split text into tokens: lowercase, split on any non-alphanumeric char,
 * drop tokens shorter than 2 chars, drop stopwords, truncate to 31 chars.
 * Order is preserved and duplicates are kept.
 * Writes at most max_tokens tokens and returns how many were written. */
int rag_tokenize(const char *text, char tokens[][RAG_MAX_WORD], int max_tokens);

/* ---------- Vector helpers ---------- */

/* Dot product of two vectors of length n. */
double rag_dot(const double *a, const double *b, int n);

/* Scale vec to unit length in place. A zero vector stays all zeros. */
void rag_normalize(double *vec, int n);

/* ---------- Index ---------- */

typedef struct RagIndex RagIndex;  /* you define the struct in mini_rag.c */

/* Build a TF-IDF index over docs. The index keeps the pointers, so the
 * strings must outlive it. n_docs may be 0. Returns NULL on failure. */
RagIndex *rag_index_build(const char **docs, int n_docs);
void      rag_index_free(RagIndex *idx);

int  rag_num_docs(const RagIndex *idx);
int  rag_vocab_size(const RagIndex *idx);

/* Id of a word (ids follow first appearance across docs, from 0), or -1. */
int  rag_word_id(const RagIndex *idx, const char *word);

/* Number of documents containing word (0 if unknown). */
int  rag_doc_freq(const RagIndex *idx, const char *word);

/* ln((1 + N) / (1 + df)) + 1, or 0.0 if the word is unknown. */
double rag_idf(const RagIndex *idx, const char *word);

/* Normalized TF-IDF vector of any text against this index's vocabulary.
 * out must have room for rag_vocab_size(idx) doubles. Unknown words are ignored. */
void rag_embed(const RagIndex *idx, const char *text, double *out);

/* ---------- Retrieval ---------- */

typedef struct {
    int    doc;    /* index into the docs array */
    double score;  /* cosine similarity, in (0, 1] */
} RagHit;

/* Top-k documents by cosine similarity to query. Only scores > 0 are returned.
 * Sorted by score descending; ties go to the lower doc index.
 * Returns the number of hits written to out (at most k). */
int rag_retrieve(const RagIndex *idx, const char *query, int k, RagHit *out);

/* ---------- Augmentation ---------- */

/* Write the prompt (format in pseudocode.md) into buf, like snprintf:
 * never writes more than size bytes, always '\0'-terminates if size > 0,
 * and returns the full length the prompt needs (excluding '\0').
 * buf may be NULL when size is 0. */
int rag_build_prompt(const RagIndex *idx, const char *question,
                     const RagHit *hits, int n_hits, char *buf, size_t size);

#endif
