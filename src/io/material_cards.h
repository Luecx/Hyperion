#pragma once

#include "io/cards.h"
#include "materials/material.h"
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

namespace sph {

// Adds the models of one card to a material. The part decides which cards belong
// together, and the equation of state has to come first.
using AddModels = std::function<void(Material&)>;
struct MaterialCard { Real density; bool has_eos; AddModels add; };
struct CardParser;

// All data cards below one *MAT or *EOS keyword (comments removed).
struct CardBlock {
    struct Line { std::string text; size_t number; };
    std::string path, keyword;
    const CardParser* parser = nullptr;
    size_t line_no = 0; // of the keyword
    std::vector<Line> lines;

    // Parses card `row`, not counting the title. Errors name file and line.
    template<size_t N, class Parse>
    auto read(size_t row, const std::array<int, N>& widths, Parse parse) const {
        if (title()) ++row;
        if (row >= lines.size()) throw std::runtime_error(path + ": " + keyword + ": missing card");
        try {
            return read_fields(lines[row].text, widths, parse);
        } catch (const std::exception& e) {
            throw std::runtime_error(path + ":" + std::to_string(lines[row].number) + ": " + keyword + ": " + e.what());
        }
    }
    bool title() const {
        return keyword.size() > 6 && keyword.compare(keyword.size() - 6, 6, "_TITLE") == 0;
    }
    size_t rows() const { return lines.size() - (title() && !lines.empty()); }
};

// One entry per supported keyword. To support another model, write a parse
// function and add it to the table in material_cards.cpp.
struct CardParser {
    const char* keyword; // without _TITLE
    void (*parse)(const CardBlock&, std::unordered_map<Id, MaterialCard>&, std::unordered_map<Id, AddModels>&);
};

// Null for keywords that are not material or EOS models.
const CardParser* find_card_parser(const std::string& keyword);

} // namespace sph
