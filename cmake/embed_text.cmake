# Embeds a UTF-8 document as a null-terminated C++ array.
if(NOT DEFINED INPUT OR NOT DEFINED OUTPUT OR NOT DEFINED SYMBOL)
    message(FATAL_ERROR "Usage: cmake -DINPUT=<file> -DOUTPUT=<source.cpp> -DSYMBOL=<name> -P embed_text.cmake")
endif()

file(READ "${INPUT}" hex HEX)
string(REPEAT "[0-9a-f]" 32 hexLine)
string(REGEX REPLACE "(${hexLine})" "\\1\n" hex "${hex}")
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "char(0x\\1), " bytes "${hex}")

file(WRITE "${OUTPUT}"
"// Generated from ${INPUT}.\n"
"namespace ui {\n"
"extern const char ${SYMBOL}[] = {\n"
"${bytes}\n"
"char(0x00)\n"
"};\n"
"} // namespace ui\n")
