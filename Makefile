CC      ?= gcc
CFLAGS  ?= -std=c11 -Wall -Wextra -g -fsanitize=address,undefined
CFLAGS  += -Isrc
LDLIBS  = -lm

SRC     = src/mini_rag.c
HDR     = src/mini_rag.h
TESTS   = tests/test_mini_rag.c
BIN     = build/test_mini_rag

test: $(BIN)
	./$(BIN)

$(BIN): $(TESTS) $(SRC) $(HDR)
	@mkdir -p build
	$(CC) $(CFLAGS) -o $@ $(TESTS) $(SRC) $(LDLIBS)

clean:
	rm -rf build

.PHONY: test clean
