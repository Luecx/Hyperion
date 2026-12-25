#pragma once
#include <algorithm>
#include <errno.h>
#include <functional>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <stdlib.h>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace sph {

// Allowed values of a number on the command line
template<class T>
struct Range {
    T    min  = std::numeric_limits<T>::lowest();
    T    max  = std::numeric_limits<T>::max();
    bool open = false;  // min itself is not allowed

    static Range at_least(T min)       { return {min, std::numeric_limits<T>::max(), false}; }
    static Range greater_than(T min)   { return {min, std::numeric_limits<T>::max(), true}; }
    static Range between(T min, T max) { return {min, max, false}; }

    bool contains(T value) const { return (open ? value > min : value >= min) && value <= max; }

    // Description for error messages, for example "at least 1"
    std::string text() const {
        std::ostringstream out;
        if (max != std::numeric_limits<T>::max()) out << "between " << min << " and " << max;
        else out << (open ? "greater than " : "at least ") << min;
        return out.str();
    }
};

// Small command line parser. Every argument is connected to a variable, and
// the value that the variable has at that time is the default:
//
//     int  steps = 100;
//     bool reuse = true;
//
//     ArgParser parser("hyperion");
//     parser.option("--steps", "N", steps, Range<int>::at_least(1), "number of time steps");
//     parser.flag("--no-reuse", reuse, false, "rebuild the neighbor list in every step");
//     if (!parser.parse(argc, argv)) std::cout << parser.help();
class ArgParser {
public:
    explicit ArgParser(std::string program) : program_(std::move(program)) {}

    // Required argument without a name. They are read in the order in which they are added.
    void positional(
        const std::string& name,
              std::string& target,
        const std::string& help) {

        positionals_.push_back({name, "", help, [&target](const std::string& value) { target = value; }});
    }

    // Option with a number. The help text shows the default if it is an allowed value.
    template<class T>
    void option(
        const std::string& name,
        const std::string& value_name,
              T&           target,
              Range<T>     range,
              std::string  help) {

        if (range.contains(target)) {
            std::ostringstream text;
            text << " (default: " << target << ")";
            help += text.str();
        }
        options_.push_back({name, value_name, help, [name, &target, range](const std::string& value) {
            target = to_number(name, value, range);
        }});
    }

    // Option with a text
    void option(
        const std::string& name,
        const std::string& value_name,
              std::string& target,
        const std::string& help) {

        options_.push_back({name, value_name, help, [&target](const std::string& value) { target = value; }});
    }

    // Option without a value. Sets the target to the given value.
    void flag(
        const std::string& name,
              bool&        target,
              bool         value,
        const std::string& help) {

        options_.push_back({name, "", help, [&target, value](const std::string&) { target = value; }});
    }

    // Reads all arguments and writes them to their variables. Returns false if
    // --help was found, and throws std::invalid_argument if anything is wrong.
    bool parse(
        int                argc,
        const char* const* argv) {

        const std::vector<std::string> arguments(argv + std::min(argc, 1), argv + argc);
        if (std::find(arguments.begin(), arguments.end(), "--help") != arguments.end()) return false;

        size_t found = 0;
        for (size_t i = 0; i < arguments.size(); ++i) {
            const std::string& argument = arguments[i];

            if (argument.empty() || argument[0] != '-') {
                if (found == positionals_.size()) fail("unexpected argument: " + argument);
                positionals_[found++].read(argument);
                continue;
            }

            const auto option = std::find_if(options_.begin(), options_.end(),
                [&](const Argument& known) { return known.name == argument; });
            if (option == options_.end()) fail("unknown option: " + argument);

            if (option->value_name.empty()) {
                option->read("");
                continue;
            }
            if (i + 1 == arguments.size()) fail("missing value for " + argument);
            option->read(arguments[++i]);
        }

        if (found < positionals_.size()) fail("missing argument: " + positionals_[found].name);
        return true;
    }

    // Lists all arguments with their description
    std::string help() const {
        size_t width = std::string("--help").size();
        for (const Argument& p : positionals_) width = std::max(width, p.label().size());
        for (const Argument& o : options_)     width = std::max(width, o.label().size());

        std::ostringstream out;
        auto line = [&](const std::string& label, const std::string& text) {
            out << "  " << label << std::string(width - label.size() + 2, ' ') << text << '\n';
        };

        out << "Usage: " << program_;
        for (const Argument& p : positionals_) out << ' ' << p.name;
        out << " [options]\n\n";

        for (const Argument& p : positionals_) line(p.label(), p.help);
        for (const Argument& o : options_)     line(o.label(), o.help);
        line("--help", "show this text");
        return out.str();
    }

private:
    struct Argument {
        std::string name;
        std::string value_name;  // empty if the argument takes no value
        std::string help;
        std::function<void(const std::string&)> read;

        std::string label() const { return value_name.empty() ? name : name + ' ' + value_name; }
    };

    std::string program_;
    std::vector<Argument> positionals_;
    std::vector<Argument> options_;

    [[noreturn]] static void fail(const std::string& message) {
        throw std::invalid_argument(message + "\nUse --help to list all options.");
    }

    // Converts the whole text to a number within the range
    template<class T>
    static T to_number(
        const std::string& name,
        const std::string& text,
              Range<T>     range) {

        // The largest type first, so that a value that does not fit is noticed
        std::conditional_t<std::is_integral_v<T>, long long, double> number;
        char* end = nullptr;
        errno = 0;
        if constexpr (std::is_integral_v<T>) number = strtoll(text.c_str(), &end, 10);
        else number = strtod(text.c_str(), &end);

        const bool complete = !errno && end != text.c_str() && !*end;
        const bool fits     = number >= std::numeric_limits<T>::lowest() && number <= std::numeric_limits<T>::max();
        if (!complete || !fits || !range.contains(T(number)))
            fail("invalid value for " + name + ": " + text + " (must be " +
                 (std::is_integral_v<T> ? "an integer " : "a number ") + range.text() + ")");
        return T(number);
    }
};

} // namespace sph
