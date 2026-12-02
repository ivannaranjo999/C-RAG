/*
 * tests/test_mini_rag.c - tests for src/mini_rag.c. Do not edit; make them pass.
 *
 *   make test        (run from the project root)
 *
 * The tests are grouped in the order of PSEUDOCODE.md, so work top to bottom.
 */
#include "mini_rag.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static int g_run = 0, g_failed = 0;

#define CHECK(cond, ...) do {                                         \
        g_run++;                                                      \
        if (!(cond)) {                                                \
            g_failed++;                                               \
            printf("  FAIL %s:%d: ", __FILE__, __LINE__);             \
            printf(__VA_ARGS__);                                      \
            printf("\n");                                             \
        }                                                             \
    } while (0)

#define NEAR(a, b) (fabs((a) - (b)) < 1e-6)
#define SECTION(name) printf("%s\n", name)

/* Small, hand-checkable corpus used by most tests. */
static const char *SMALL[] = { "apple banana", "apple cherry", "durian" };
#define N_SMALL 3

/* Realistic corpus for the end-to-end tests. */
static const char *KB[] = {
    "The Model X kettle has a 1.7 litre capacity and boils water in about 3 minutes.",
    "All kettles come with a two year warranty. The warranty covers manufacturing "
        "defects but not damage caused by limescale.",
    "To descale the kettle, fill it with equal parts water and white vinegar, "
        "boil, and let it rest for one hour before rinsing.",
    "Our office in Madrid is open Monday to Friday from 9:00 to 18:00.",
    "Returns are accepted within 30 days of purchase if the product is unused "
        "and in its original packaging.",
    "The Model Y toaster has four slots and seven browning levels.",
};
#define N_KB 6

/* ------------------------------------------------------------------ */
/* 1. Stopwords                                                        */
/* ------------------------------------------------------------------ */
static void test_stopwords(void) {
    SECTION("1. rag_is_stopword");
    const char *yes[] = { "the", "and", "is", "how", "what", "of", "a" };
    const char *no[]  = { "kettle", "warranty", "apple", "theory", "" };
    for (size_t i = 0; i < sizeof yes / sizeof *yes; i++)
        CHECK(rag_is_stopword(yes[i]) == 1, "\"%s\" should be a stopword", yes[i]);
    for (size_t i = 0; i < sizeof no / sizeof *no; i++)
        CHECK(rag_is_stopword(no[i]) == 0, "\"%s\" should NOT be a stopword", no[i]);
}

/* ------------------------------------------------------------------ */
/* 2. Tokenizer                                                        */
/* ------------------------------------------------------------------ */
static int tokens_equal(const char *text, int max, const char **expected, int n_exp) {
    char tok[64][RAG_MAX_WORD];
    memset(tok, 0, sizeof tok);
    int n = rag_tokenize(text, tok, max);
    if (n != n_exp) {
        printf("    tokenize(\"%s\") returned %d tokens, expected %d\n", text, n, n_exp);
        return 0;
    }
    for (int i = 0; i < n; i++)
        if (strcmp(tok[i], expected[i]) != 0) {
            printf("    tokenize(\"%s\") token %d is \"%s\", expected \"%s\"\n",
                   text, i, tok[i], expected[i]);
            return 0;
        }
    return 1;
}

static void test_tokenize(void) {
    SECTION("2. rag_tokenize");
    { const char *e[] = { "hello", "world" };
      CHECK(tokens_equal("Hello, World!", 64, e, 2), "lowercases and splits on punctuation"); }
    { const char *e[] = { "cat", "dog" };
      CHECK(tokens_equal("The cat AND the dog", 64, e, 2), "removes stopwords (any case)"); }
    { const char *e[] = { "x1", "ok" };
      CHECK(tokens_equal("a b c x1 ok", 64, e, 2), "drops 1-char tokens, keeps digits"); }
    { const char *e[] = { "c3po", "r2d2" };
      CHECK(tokens_equal("C3PO-R2D2", 64, e, 2), "splits on hyphen"); }
    { const char *e[] = { "kettle", "kettle" };
      CHECK(tokens_equal("kettle kettle", 64, e, 2), "keeps duplicates"); }
    { const char *e[] = { "one", "two" };
      CHECK(tokens_equal("one two three four", 2, e, 2), "respects max_tokens"); }
    CHECK(tokens_equal("", 64, NULL, 0), "empty string gives 0 tokens");
    CHECK(tokens_equal("   ...!!! ", 64, NULL, 0), "only separators gives 0 tokens");
    CHECK(tokens_equal("the and of", 64, NULL, 0), "only stopwords gives 0 tokens");
    {
        char longword[50];
        memset(longword, 'z', 40); longword[40] = '\0';
        char tok[4][RAG_MAX_WORD];
        int n = rag_tokenize(longword, tok, 4);
        CHECK(n == 1 && strlen(tok[0]) == RAG_MAX_WORD - 1,
              "40-char word is truncated to %d chars (got n=%d, len=%zu)",
              RAG_MAX_WORD - 1, n, n == 1 ? strlen(tok[0]) : (size_t)0);
    }
}

/* ------------------------------------------------------------------ */
/* 3. Vector helpers                                                   */
/* ------------------------------------------------------------------ */
static void test_vectors(void) {
    SECTION("3. rag_dot / rag_normalize");
    double a[] = { 1, 2, 3 }, b[] = { 4, -5, 6 };
    CHECK(NEAR(rag_dot(a, b, 3), 12.0), "dot([1,2,3],[4,-5,6]) == 12, got %f", rag_dot(a, b, 3));
    CHECK(NEAR(rag_dot(a, b, 0), 0.0), "dot of length 0 is 0");

    double v[] = { 3, 4 };
    rag_normalize(v, 2);
    CHECK(NEAR(v[0], 0.6) && NEAR(v[1], 0.8), "normalize([3,4]) == [0.6,0.8], got [%f,%f]", v[0], v[1]);

    double z[] = { 0, 0, 0 };
    rag_normalize(z, 3);
    CHECK(z[0] == 0 && z[1] == 0 && z[2] == 0, "normalize(zero vector) stays zero (no NaN)");
}

/* ------------------------------------------------------------------ */
/* 4. Index building                                                   */
/* ------------------------------------------------------------------ */
static void test_index(void) {
    SECTION("4. rag_index_build / vocabulary / df / idf");
    RagIndex *idx = rag_index_build(SMALL, N_SMALL);
    CHECK(idx != NULL, "rag_index_build returned NULL");
    if (!idx) return;

    CHECK(rag_num_docs(idx) == 3, "num_docs == 3, got %d", rag_num_docs(idx));
    CHECK(rag_vocab_size(idx) == 4, "vocab_size == 4, got %d", rag_vocab_size(idx));

    const char *words[] = { "apple", "banana", "cherry", "durian" };
    for (int i = 0; i < 4; i++)
        CHECK(rag_word_id(idx, words[i]) == i, "word_id(\"%s\") == %d, got %d",
              words[i], i, rag_word_id(idx, words[i]));
    CHECK(rag_word_id(idx, "zebra") == -1, "unknown word id is -1");

    CHECK(rag_doc_freq(idx, "apple") == 2, "df(apple) == 2, got %d", rag_doc_freq(idx, "apple"));
    CHECK(rag_doc_freq(idx, "banana") == 1, "df(banana) == 1, got %d", rag_doc_freq(idx, "banana"));
    CHECK(rag_doc_freq(idx, "zebra") == 0, "df(unknown) == 0");

    double idf_apple = log(4.0 / 3.0) + 1.0;   /* N=3, df=2 */
    double idf_banana = log(4.0 / 2.0) + 1.0;  /* N=3, df=1 */
    CHECK(NEAR(rag_idf(idx, "apple"), idf_apple), "idf(apple) == %f, got %f", idf_apple, rag_idf(idx, "apple"));
    CHECK(NEAR(rag_idf(idx, "banana"), idf_banana), "idf(banana) == %f, got %f", idf_banana, rag_idf(idx, "banana"));
    CHECK(rag_idf(idx, "zebra") == 0.0, "idf(unknown) == 0");
    rag_index_free(idx);

    /* df counts documents, not occurrences */
    const char *rep[] = { "pie pie pie", "pie" };
    idx = rag_index_build(rep, 2);
    CHECK(idx != NULL, "rag_index_build returned NULL");
    if (idx) {
        CHECK(rag_doc_freq(idx, "pie") == 2, "df counts each doc once, got %d", rag_doc_freq(idx, "pie"));
        rag_index_free(idx);
    }

    /* stopwords never enter the vocabulary */
    const char *sw[] = { "The apple and the pie" };
    idx = rag_index_build(sw, 1);
    CHECK(idx != NULL, "rag_index_build returned NULL");
    if (idx) {
        CHECK(rag_vocab_size(idx) == 2, "stopwords excluded from vocab, size %d", rag_vocab_size(idx));
        CHECK(rag_word_id(idx, "the") == -1, "\"the\" is not in vocab");
        rag_index_free(idx);
    }

    /* empty index is valid */
    idx = rag_index_build(NULL, 0);
    CHECK(idx != NULL, "empty index should not be NULL");
    if (idx) {
        CHECK(rag_num_docs(idx) == 0 && rag_vocab_size(idx) == 0, "empty index has 0 docs, 0 words");
        RagHit h[2];
        CHECK(rag_retrieve(idx, "anything", 2, h) == 0, "retrieve on empty index gives 0 hits");
        rag_index_free(idx);
    }
}

/* ------------------------------------------------------------------ */
/* 5. Embedding                                                        */
/* ------------------------------------------------------------------ */
static void test_embed(void) {
    SECTION("5. rag_embed");
    RagIndex *idx = rag_index_build(SMALL, N_SMALL);
    CHECK(idx != NULL, "rag_index_build returned NULL");
    if (!idx) return;

    double v[4];
    rag_embed(idx, "apple apple", v);
    CHECK(NEAR(v[0], 1) && NEAR(v[1], 0) && NEAR(v[2], 0) && NEAR(v[3], 0),
          "embed(\"apple apple\") == [1,0,0,0], got [%f,%f,%f,%f]", v[0], v[1], v[2], v[3]);

    double ia = log(4.0 / 3.0) + 1.0, ib = log(2.0) + 1.0;
    double x = 1 * ia, y = 2 * ib, n = sqrt(x * x + y * y);
    rag_embed(idx, "Apple banana, BANANA!", v);
    CHECK(NEAR(v[0], x / n) && NEAR(v[1], y / n) && NEAR(v[2], 0) && NEAR(v[3], 0),
          "embed(\"Apple banana, BANANA!\") == [%f,%f,0,0], got [%f,%f,%f,%f]",
          x / n, y / n, v[0], v[1], v[2], v[3]);

    rag_embed(idx, "zebra the giraffe", v);
    CHECK(v[0] == 0 && v[1] == 0 && v[2] == 0 && v[3] == 0, "unknown words give a zero vector");

    rag_embed(idx, "apple zebra", v);
    CHECK(NEAR(v[0], 1), "unknown words are ignored, not counted, got v[0]=%f", v[0]);

    rag_index_free(idx);
}

/* ------------------------------------------------------------------ */
/* 6. Retrieval                                                        */
/* ------------------------------------------------------------------ */
static void test_retrieve(void) {
    SECTION("6. rag_retrieve");
    RagIndex *idx = rag_index_build(SMALL, N_SMALL);
    CHECK(idx != NULL, "rag_index_build returned NULL");
    if (!idx) return;

    RagHit h[3];
    double ia = log(4.0 / 3.0) + 1.0, ib = log(2.0) + 1.0;
    double doc0_banana = ib / sqrt(ia * ia + ib * ib);

    int n = rag_retrieve(idx, "banana", 3, h);
    CHECK(n == 1, "\"banana\" matches exactly 1 doc, got %d", n);
    CHECK(n >= 1 && h[0].doc == 0, "\"banana\" best doc is 0");
    CHECK(n >= 1 && NEAR(h[0].score, doc0_banana), "score == %f, got %f", doc0_banana, n >= 1 ? h[0].score : -1);

    n = rag_retrieve(idx, "apple", 3, h);
    CHECK(n == 2, "\"apple\" matches 2 docs, got %d", n);
    CHECK(n == 2 && h[0].doc == 0 && h[1].doc == 1, "equal scores: lower doc index first");
    CHECK(n == 2 && NEAR(h[0].score, h[1].score), "docs 0 and 1 tie for \"apple\"");

    n = rag_retrieve(idx, "durian banana", 3, h);
    CHECK(n == 2, "\"durian banana\" matches 2 docs, got %d", n);
    CHECK(n == 2 && h[0].doc == 2 && h[1].doc == 0, "sorted by score: doc 2 then doc 0");
    CHECK(n == 2 && h[0].score > h[1].score, "scores are descending");

    n = rag_retrieve(idx, "durian banana", 1, h);
    CHECK(n == 1 && h[0].doc == 2, "k=1 returns only the best hit");

    CHECK(rag_retrieve(idx, "zebra", 3, h) == 0, "no overlap gives 0 hits");
    CHECK(rag_retrieve(idx, "the and of", 3, h) == 0, "stopword-only query gives 0 hits");
    CHECK(rag_retrieve(idx, "", 3, h) == 0, "empty query gives 0 hits");

    n = rag_retrieve(idx, "durian", 3, h);
    CHECK(n == 1 && NEAR(h[0].score, 1.0), "identical text scores 1.0");

    rag_index_free(idx);
}

/* ------------------------------------------------------------------ */
/* 7. Prompt                                                           */
/* ------------------------------------------------------------------ */
static void test_prompt(void) {
    SECTION("7. rag_build_prompt");
    RagIndex *idx = rag_index_build(SMALL, N_SMALL);
    CHECK(idx != NULL, "rag_index_build returned NULL");
    if (!idx) return;

    const char *expected =
        "Answer the question using ONLY the context below. "
        "If the answer is not in the context, say you don't know.\n"
        "\n"
        "Context:\n"
        "- durian\n"
        "- apple banana\n"
        "\n"
        "Question: durian or banana?\n"
        "Answer:\n";
    RagHit hits[] = { { 2, 0.9 }, { 0, 0.5 } };

    char buf[1024];
    memset(buf, 'X', sizeof buf);
    int len = rag_build_prompt(idx, "durian or banana?", hits, 2, buf, sizeof buf);
    CHECK(strcmp(buf, expected) == 0, "prompt text mismatch.\n--- expected ---\n%s--- got ---\n%s", expected, buf);
    CHECK(len == (int)strlen(expected), "returns length %zu, got %d", strlen(expected), len);

    int need = rag_build_prompt(idx, "durian or banana?", hits, 2, NULL, 0);
    CHECK(need == (int)strlen(expected), "NULL/0 buffer returns needed length %zu, got %d", strlen(expected), need);

    char small[16];
    memset(small, 'X', sizeof small);
    len = rag_build_prompt(idx, "durian or banana?", hits, 2, small, sizeof small);
    CHECK(small[15] == '\0' && strncmp(small, expected, 15) == 0, "truncates safely to 15 chars + '\\0'");
    CHECK(len == (int)strlen(expected), "truncated call still returns full length");

    const char *expected_empty =
        "Answer the question using ONLY the context below. "
        "If the answer is not in the context, say you don't know.\n"
        "\n"
        "Context:\n"
        "(no relevant documents found)\n"
        "\n"
        "Question: zebra?\n"
        "Answer:\n";
    rag_build_prompt(idx, "zebra?", NULL, 0, buf, sizeof buf);
    CHECK(strcmp(buf, expected_empty) == 0, "empty-context prompt mismatch.\n--- expected ---\n%s--- got ---\n%s",
          expected_empty, buf);

    rag_index_free(idx);
}

/* ------------------------------------------------------------------ */
/* 8. End to end                                                       */
/* ------------------------------------------------------------------ */
static void expect_top(RagIndex *idx, const char *q, int want) {
    RagHit h[3];
    int n = rag_retrieve(idx, q, 3, h);
    CHECK(n > 0 && h[0].doc == want, "\"%s\" -> doc %d, got %s%d", q, want,
          n > 0 ? "doc " : "no hits ", n > 0 ? h[0].doc : n);
}

static void test_end_to_end(void) {
    SECTION("8. end to end on the kettle knowledge base");
    RagIndex *idx = rag_index_build(KB, N_KB);
    CHECK(idx != NULL, "rag_index_build returned NULL");
    if (!idx) return;

    expect_top(idx, "How long is the warranty?", 1);
    expect_top(idx, "How do I descale my kettle?", 2);
    expect_top(idx, "toaster browning levels", 5);
    expect_top(idx, "When is the Madrid office open?", 3);
    expect_top(idx, "Can I return an unused product?", 4);
    expect_top(idx, "kettle capacity in litres", 0);

    RagHit h[3];
    CHECK(rag_retrieve(idx, "What is the capital of Peru?", 3, h) == 0,
          "an off-topic question retrieves nothing");

    int n = rag_retrieve(idx, "kettle", 3, h);
    for (int i = 0; i < n; i++)
        CHECK(h[i].score > 0 && h[i].score <= 1.0 + 1e-9, "scores are in (0, 1], got %f", h[i].score);

    rag_index_free(idx);
}

int main(void) {
    test_stopwords();
    test_tokenize();
    test_vectors();
    test_index();
    test_embed();
    test_retrieve();
    test_prompt();
    test_end_to_end();

    printf("\n%d/%d checks passed\n", g_run - g_failed, g_run);
    return g_failed ? 1 : 0;
}
