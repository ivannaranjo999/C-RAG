#include "mini_rag.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <math.h>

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

RagIndex *rag_index_build(const char **docs, int n_docs) {
    (void)docs; (void)n_docs;
    return NULL; /* TODO */
}

void rag_index_free(RagIndex *idx) {
    (void)idx; /* TODO */
}

int rag_num_docs(const RagIndex *idx) {
    (void)idx;
    return 0; /* TODO */
}

int rag_vocab_size(const RagIndex *idx) {
    (void)idx;
    return 0; /* TODO */
}

int rag_word_id(const RagIndex *idx, const char *word) {
    (void)idx; (void)word;
    return -1; /* TODO */
}

int rag_doc_freq(const RagIndex *idx, const char *word) {
    (void)idx; (void)word;
    return 0; /* TODO */
}

double rag_idf(const RagIndex *idx, const char *word) {
    (void)idx; (void)word;
    return 0.0; /* TODO */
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
