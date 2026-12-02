#include "mini_rag.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <math.h>

#define RAG_MAX_TOKENS 256   /* max tokens in a document */

struct RagIndex {
    const char **docs;                          /* Pointer to array of docs */
    int n_docs;                                 /* Number of docs */
    char vocab[RAG_MAX_VOCAB][RAG_MAX_WORD];    /* Array of vocab */
    int vocab_size;                             /* Rows of vocab in use */
    int df[RAG_MAX_VOCAB];                      /* How many docs contain the word */
    double *vectors;                            /* n_docs * vocab_size, allocated on heap */
};


static const char *const STOPWORDS[] = {
    "a", "about", "all", "an", "and", "are", "as", "at", "be", "but",
    "by", "can", "do", "does", "for", "from", "how", "i", "if", "in",
    "is", "it", "its", "my", "not", "of", "on", "or", "our", "that",
    "the", "this", "to", "was", "were", "what", "with", "you", "your",
};
#define N_STOPWORDS (sizeof STOPWORDS / sizeof STOPWORDS[0])

int rag_is_stopword(const char *word) {
    for (size_t i = 0; i < N_STOPWORDS; ++i)
        if (strcmp(STOPWORDS[i], word) == 0) return 1;

    return 0;
}

int rag_tokenize(const char *text, char tokens[][RAG_MAX_WORD], int max_tokens) {
    int count = 0;
    char curr[RAG_MAX_WORD] = {0};
    int length_curr = 0;
    size_t length_text = strlen(text);

    for (size_t i = 0; i <= length_text; ++i){
        if (isalnum((unsigned char)text[i])){
            if (length_curr < RAG_MAX_WORD - 1){
                curr[length_curr++] = tolower((unsigned char)text[i]);
            }
        } else { /* Separator or end of text */
            if ((length_curr >= 2) && !(rag_is_stopword(curr))){
                if (count == max_tokens) return count;
                strcpy(tokens[count++],curr);
            }
            memset(curr, 0, RAG_MAX_WORD);
            length_curr = 0;
        }
    }

    return count;
}

double rag_dot(const double *a, const double *b, int n) {
    double sum = 0.0;
    for (int i = 0; i < n ; ++i){
        sum += a[i]*b[i];
    }

    return sum;
}

void rag_normalize(double *vec, int n) {
    double length = sqrt(rag_dot(vec,vec,n));

    if (length > 0){
        for (int i = 0; i < n; ++i){
            vec[i] = vec[i] / length;
        }
    }
}

/* IDF of the word with id i: ln((1 + N) / (1 + df)) + 1 */
static double idf_of(const RagIndex *idx, int i) {
    return log((1.0 + idx->n_docs) / (1.0 + idx->df[i])) + 1.0;
}

RagIndex *rag_index_build(const char **docs, int n_docs) {
    if ((n_docs < 0) || (n_docs > RAG_MAX_DOCS)) return NULL;

    RagIndex *idx = calloc(1, sizeof(RagIndex));
    if (!idx) return NULL;

    idx->docs = docs;
    idx->n_docs = n_docs;

    /* Tokenize each doc and store tokens in vocab */
    char tokens[RAG_MAX_TOKENS][RAG_MAX_WORD];
    for (int d = 0; d < n_docs; ++d) {
        int n = rag_tokenize(docs[d], tokens, RAG_MAX_TOKENS);
        for (int t = 0; t < n; ++t) {
            if((rag_word_id(idx, tokens[t]) == -1) && (idx->vocab_size < RAG_MAX_VOCAB)){
                strcpy(idx->vocab[idx->vocab_size++],tokens[t]);
            }
        }
    }

    /* Allocate vectors */
    size_t cells = (size_t)n_docs * idx->vocab_size;
    idx->vectors = calloc(cells > 0 ? cells : 1, sizeof(double));
    if (!idx->vectors) {
        rag_index_free(idx);
        return NULL;
    }

    /* Term freq */
    for (int d = 0; d < n_docs; ++d) {
        /* Get first vector of the doc */
        double *row = idx->vectors + (size_t)d * idx->vocab_size;
        int n = rag_tokenize(docs[d], tokens, RAG_MAX_TOKENS);
        for (int t = 0; t < n; ++t) {
            int id = rag_word_id(idx, tokens[t]);
            if (id != -1) row[id]++;
        }
    }

    /* Doc freq */
    for (int d = 0; d < n_docs; ++d) {
        /* Get first vector of the doc */
        double *row = idx->vectors + (size_t)d * idx->vocab_size;
        for (int id = 0; id < idx->vocab_size; ++id) {
            if(row[id] > 0) idx->df[id]++;
        }
    }

    /* TF-IDF: weight each count by its word's idf, then normalize each row */
    for (int d = 0; d < n_docs; ++d) {
        double *row = idx->vectors + (size_t)d * idx->vocab_size;
        for (int id = 0; id < idx->vocab_size; ++id) {
            row[id] *= idf_of(idx, id);
        }
        rag_normalize(row, idx->vocab_size);
    }

    return idx;
}

void rag_index_free(RagIndex *idx) {
    if (!idx) return;
    free(idx->vectors);
    free(idx);
    return;
}

int rag_num_docs(const RagIndex *idx) {
    if (!idx) return -1;
    return idx->n_docs;
}

int rag_vocab_size(const RagIndex *idx) {
    if (!idx) return -1;
    return idx->vocab_size;
}

int rag_word_id(const RagIndex *idx, const char *word) {
    if (!idx) return -1;
    for (int i = 0; i < idx->vocab_size; ++i){
        if (strcmp(idx->vocab[i], word) == 0) return i;
    }
    return -1;
}

int rag_doc_freq(const RagIndex *idx, const char *word) {
    int id = rag_word_id(idx, word);
    return id == -1 ? 0 : idx->df[id];
}

double rag_idf(const RagIndex *idx, const char *word) {
    int id = rag_word_id(idx, word);
    return id == -1 ? 0.0 : idf_of(idx, id);
}

void rag_embed(const RagIndex *idx, const char *text, double *out) {
    (void)idx; (void)text; (void)out;
    /* TODO */
}

int rag_retrieve(const RagIndex *idx, const char *query, int k, RagHit *out) {
    (void)idx; (void)query; (void)k; (void)out;
    return 0; /* TODO */
}

int rag_build_prompt(const RagIndex *idx, const char *question,
                     const RagHit *hits, int n_hits, char *buf, size_t size) {
    (void)idx; (void)question; (void)hits; (void)n_hits;
    if (buf && size > 0) buf[0] = '\0';
    return 0; /* TODO */
}
