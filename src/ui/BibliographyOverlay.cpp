#include "BibliographyOverlay.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace ui {
namespace {

struct ReferenceLink {
    juce::String label;
    juce::String address;
};

struct Reference {
    juce::String citation;
    juce::StringArray notes;
    std::vector<ReferenceLink> links;
    bool source = false;
};

struct Section {
    juce::String title;
    std::vector<Reference> references;
};

juce::String extractLinks(const juce::String& text, std::vector<ReferenceLink>& links)
{
    juce::String display;
    int from = 0;
    const int length = text.length();
    while (from < length) {
        int start = length;
        for (const auto* prefix : {"https://", "http://", "doi:"}) {
            const int candidate = text.indexOf(from, prefix);
            if (candidate >= 0)
                start = std::min(start, candidate);
        }
        display << text.substring(from, start);
        if (start == length)
            break;
        int end = start;
        while (end < length && !juce::CharacterFunctions::isWhitespace(text[end]) &&
               text[end] != '<' && text[end] != '>' && text[end] != '`' && text[end] != '"')
            ++end;

        const auto token = text.substring(start, end);
        const auto linkText = token.trimCharactersAtEnd(".,;:)]");
        if (linkText.startsWithIgnoreCase("doi:")) {
            links.push_back({linkText, "https://doi.org/" + linkText.substring(4)});
        } else {
            links.push_back({linkText.fromFirstOccurrenceOf("://", false, false), linkText});
        }
        display = display.trimCharactersAtEnd(" ,;");
        display << token.substring(linkText.length());
        from = end;
    }
    return display.trim();
}

std::vector<Section> parseBibliography()
{
    std::vector<Section> sections;
    for (const auto& line : juce::StringArray::fromLines(juce::String::fromUTF8(kBibliographyMarkdown))) {
        const auto trimmed = line.trim();
        if (line.startsWith("## ")) {
            sections.push_back({line.substring(3), {}});
        } else if (!sections.empty() && trimmed.isNotEmpty()) {
            auto& references = sections.back().references;
            if (line.startsWith("- ") || references.empty() || !juce::CharacterFunctions::isWhitespace(line[0])) {
                auto& entry = references.emplace_back();
                entry.source = line.startsWith("- ");
                entry.citation = extractLinks(entry.source ? line.substring(2) : line, entry.links);
            } else {
                auto& entry = references.back();
                const auto note = trimmed.startsWith("- ") ? trimmed.substring(2) : trimmed;
                if (note != "Informs:")
                    entry.notes.add(extractLinks(note, entry.links));
            }
        }
    }
    return sections;
}

juce::AttributedString styledText(const juce::String& text, float height, juce::Colour colour, bool citation)
{
    juce::AttributedString attributed;
    attributed.setLineSpacing(3.0f);
    const int firstQuote = citation ? text.indexOfChar('"') : -1;
    const int lastQuote = citation ? text.indexOfChar(firstQuote + 1, '"') : -1;
    bool italic = false;
    bool code = false;
    int start = 0;
    const auto append = [&](int end) {
        if (end <= start)
            return;
        const bool bold = lastQuote > firstQuote && end <= lastQuote + 1;
        const int style = italic ? juce::Font::italic : (bold ? juce::Font::bold : juce::Font::plain);
        const auto font = code ? juce::FontOptions("Menlo", height - 1.0f, juce::Font::plain) : juce::FontOptions(height, style);
        attributed.append(text.substring(start, end), juce::Font(font), colour);
    };
    for (int i = 0; i < text.length(); ++i) {
        const auto ch = text[i];
        if (ch == '`' || (ch == '*' && !code)) {
            append(i);
            start = i + 1;
            if (ch == '`')
                code = !code;
            else
                italic = !italic;
        } else if (i == lastQuote) {
            append(i + 1);
            start = i + 1;
        }
    }
    append(text.length());
    return attributed;
}

bool matches(const Section& section, const Reference& entry, const juce::StringArray& terms)
{
    auto text = section.title + " " + entry.citation + " " + entry.notes.joinIntoString(" ");
    for (const auto& link : entry.links)
        text << " " << link.address;
    return std::all_of(terms.begin(), terms.end(), [&text](const auto& term) { return text.containsIgnoreCase(term); });
}

class ReferenceRow final : public juce::Component {
public:
    explicit ReferenceRow(const Reference& entry)
        : citation_(styledText(entry.citation, 14.0f, kTextColour, entry.source))
    {
        if (!entry.notes.isEmpty()) {
            juce::String notes;
            if (!entry.notes[0].startsWith("Informs"))
                notes = "Informs:";
            for (const auto& note : entry.notes) {
                if (notes.isNotEmpty())
                    notes << "\n";
                if (!note.startsWith("Informs"))
                    notes << juce::String::fromUTF8("• ");
                notes << note;
            }
            notes_ = styledText(notes, 12.5f, kDimTextColour, false);
        }
        for (const auto& link : entry.links) {
            auto button = std::make_unique<juce::HyperlinkButton>(link.label, juce::URL(link.address));
            button->setFont(juce::Font(juce::FontOptions(12.0f)), false, juce::Justification::centredLeft);
            button->setColour(juce::HyperlinkButton::textColourId, kAccentColour);
            button->setTooltip(link.address);
            addAndMakeVisible(*button);
            links_.push_back(std::move(button));
        }
    }

    int arrange(int y, int width)
    {
        constexpr int inset = 11;
        constexpr int linkHeight = 20;
        citationLayout_.createLayout(citation_, float(width - 2 * inset));
        notesLayout_.createLayout(notes_, float(width - 2 * inset));
        int height = inset + juce::roundToInt(std::ceil(citationLayout_.getHeight()));
        notesY_ = height + 5;
        if (notes_.getText().isNotEmpty())
            height = notesY_ + juce::roundToInt(std::ceil(notesLayout_.getHeight()));
        if (!links_.empty())
            height += 4;
        for (auto& link : links_) {
            link->setBounds(inset, height, width - 2 * inset, linkHeight);
            height += linkHeight;
        }
        setBounds(0, y, width, height + inset);
        return getHeight();
    }

    void paint(juce::Graphics& g) override
    {
        const auto card = getLocalBounds().toFloat().reduced(0.5f);
        g.setColour(kWellColour);
        g.fillRoundedRectangle(card, 5.0f);
        g.setColour(kPanelBorderColour);
        g.drawRoundedRectangle(card, 5.0f, 1.0f);
        const float width = float(getWidth() - 22);
        citationLayout_.draw(g, {11.0f, 11.0f, width, citationLayout_.getHeight()});
        if (notes_.getText().isNotEmpty())
            notesLayout_.draw(g, {11.0f, float(notesY_), width, notesLayout_.getHeight()});
    }

private:
    juce::AttributedString citation_, notes_;
    juce::TextLayout citationLayout_, notesLayout_;
    int notesY_ = 0;
    std::vector<std::unique_ptr<juce::HyperlinkButton>> links_;
};

} // namespace

class BibliographyOverlay::Results final : public juce::Component {
public:
    Results() : sections_(parseBibliography()) {}

    int setQuery(const juce::String& query)
    {
        auto terms = juce::StringArray::fromTokens(query.trim(), true);
        terms.removeEmptyStrings();
        displayed_.clear();
        int matchesFound = 0;
        for (const auto& section : sections_) {
            DisplayedSection display{section.title, 0, {}};
            for (const auto& entry : section.references) {
                if (!matches(section, entry, terms))
                    continue;
                auto row = std::make_unique<ReferenceRow>(entry);
                addAndMakeVisible(*row);
                display.rows.push_back(std::move(row));
                if (entry.source)
                    ++matchesFound;
            }
            if (!display.rows.empty())
                displayed_.push_back(std::move(display));
        }
        return matchesFound;
    }

    void arrange(int width)
    {
        int y = 0;
        for (auto& section : displayed_) {
            section.y = y;
            y += 27;
            for (auto& row : section.rows)
                y += row->arrange(y, width) + 7;
            y += 6;
        }
        setSize(width, std::max(40, y));
        repaint();
    }

    void paint(juce::Graphics& g) override
    {
        for (const auto& section : displayed_) {
            g.setColour(kAccentColour);
            g.setFont(juce::FontOptions(13.0f, juce::Font::bold));
            g.drawText(section.title, juce::Rectangle<int>{1, section.y, getWidth() - 2, 24}, juce::Justification::centredLeft);
            g.setColour(kPanelBorderColour);
            g.drawHorizontalLine(section.y + 23, 0.0f, float(getWidth()));
        }
        if (displayed_.empty()) {
            g.setColour(kDimTextColour);
            g.setFont(juce::FontOptions(14.0f));
            g.drawText("No references match this search.", getLocalBounds(), juce::Justification::centred);
        }
    }

private:
    struct DisplayedSection {
        juce::String title;
        int y;
        std::vector<std::unique_ptr<ReferenceRow>> rows;
    };
    const std::vector<Section> sections_;
    std::vector<DisplayedSection> displayed_;
};

BibliographyOverlay::BibliographyOverlay(AppMenuAction view, const StickworksProcessor::Status& status)
    : view_(view), bibliography_(view == AppMenuAction::bibliography)
{
    setComponentID(bibliography_ ? "bibliography_overlay" : "information_overlay");
    setWantsKeyboardFocus(true);
    setFocusContainerType(FocusContainerType::keyboardFocusContainer);
    addAndMakeVisible(sheet_);
    sheet_.addAndMakeVisible(close_);
    close_.setComponentID("overlay_close");
    close_.setTooltip("Close");
    close_.onClick = [this] { dismiss(); };

    if (bibliography_) {
        title_ = "Bibliography & Physical Modeling References";
        results_ = std::make_unique<Results>();
        results_->setComponentID("bibliography_results");
        search_.setComponentID("bibliography_search");
        count_.setComponentID("bibliography_count");
        copy_.setComponentID("bibliography_copy");
        viewport_.setComponentID("bibliography_viewport");
        search_.setTextToShowWhenEmpty("Filter by author, Model, or topic (Bilbao, SAV, FDTD, snare, waveguide)",
                                      kDimTextColour);
        search_.setColour(juce::TextEditor::backgroundColourId, kWellColour);
        search_.setColour(juce::TextEditor::outlineColourId, kPanelBorderColour);
        search_.setColour(juce::TextEditor::focusedOutlineColourId, kAccentColour);
        search_.onTextChange = [this] { filter(); };
        search_.onEscapeKey = [this] { dismiss(); };
        copy_.onClick = [] { juce::SystemClipboard::copyTextToClipboard(juce::String::fromUTF8(kBibliographyMarkdown)); };
        viewport_.setScrollBarsShown(true, false);
        viewport_.setViewedComponent(results_.get(), false);
        setUpText(count_, 11.0f, kAccentColour);
        count_.setJustificationType(juce::Justification::centred);
        count_.setColour(juce::Label::backgroundColourId, kSelectedColour);
        for (juce::Component* child : std::initializer_list<juce::Component*>{&search_, &count_, &copy_, &viewport_})
            sheet_.addAndMakeVisible(child);
        filter();
    } else if (view == AppMenuAction::shortcuts) {
        title_ = "Keyboard & Mouse Shortcuts";
        headings_.addArray({"Play the kit", "Mouse and sliders"});
        paragraphs_.addArray({
            juce::String::fromUTF8("A  Kick     S  Snare     W  Rimshot     E  X-Stick\n"
                                  "D / F / G  Toms     H / U / J  Hi-Hat\n"
                                  "K / I  Crashes     L / O  Ride and Bell     ;  Cowbell\n"
                                  "1–0  Extra slots with Models assigned"),
            "Click near the top of a pad for a hard Strike, or near the bottom for a ghost note.\n"
            "Right-click a pad for Drum properties or a slot row for its Model and actions.\n"
            "Alt+Click a pad to Choke. Double-click a slider to reset it.\n"
            "Hold Command or Shift before dragging a slider for fine control."
        });
    } else {
        title_ = "About Stickworks";
        headings_.addArray({"Stickworks " JucePlugin_VersionString "  /  Pre-Beta", "Drum recordings"});
        juce::String audio = "Audio device inactive";
        if (status.sampleRate > 0.0)
            audio = juce::String(status.sampleRate, 0) + " Hz  /  " + juce::String(status.blockSize) + " samples per block";
        paragraphs_.addArray({
            juce::String("Physical modeling with Metal GPU and arm64 NEON SIMD.\n") + audio,
            "Virtuosity Drums by Versilian Studios and Karoryfer Samples, recorded at "
            "Virtuosity Musical Instruments in Boston and released under CC0 1.0."
        });
    }
    setName(title_);
}

BibliographyOverlay::~BibliographyOverlay() = default;

void BibliographyOverlay::open()
{
    setVisible(true);
    toFront(false);
    if (!isShowing())
        return;
    if (bibliography_)
        search_.grabKeyboardFocus();
    else
        grabKeyboardFocus();
}

void BibliographyOverlay::dismiss()
{
    setVisible(false);
    if (onDismiss)
        onDismiss();
}

void BibliographyOverlay::filter()
{
    const int count = results_->setQuery(search_.getText());
    count_.setText(juce::String(count) + (count == 1 ? " source" : " sources"), juce::dontSendNotification);
    if (!viewport_.getBounds().isEmpty())
        results_->arrange(viewport_.getWidth() - viewport_.getScrollBarThickness() - 5);
    viewport_.setViewPosition(0, 0);
}

bool BibliographyOverlay::keyPressed(const juce::KeyPress& key)
{
    if (!key.isKeyCode(juce::KeyPress::escapeKey))
        return false;
    dismiss();
    return true;
}

void BibliographyOverlay::mouseDown(const juce::MouseEvent& event)
{
    if (!sheet_.getBounds().contains(event.getPosition()))
        dismiss();
}

void BibliographyOverlay::resized()
{
    const int desiredHeight = bibliography_ ? 490 : (view_ == AppMenuAction::shortcuts ? 332 : 260);
    sheet_.setBounds(getLocalBounds().withSizeKeepingCentre(std::min(760, getWidth() - 48),
                                                           std::min(desiredHeight, getHeight() - 36)));
    auto content = sheet_.getLocalBounds().reduced(18, 15);
    auto header = content.removeFromTop(28);
    close_.setBounds(header.removeFromRight(28));
    if (bibliography_) {
        header.removeFromRight(8);
        copy_.setBounds(header.removeFromRight(118));
        header.removeFromRight(10);
        count_.setBounds(header.removeFromRight(78).reduced(0, 4));
        content.removeFromTop(10);
        search_.setBounds(content.removeFromTop(30));
        content.removeFromTop(11);
        viewport_.setBounds(content);
        results_->arrange(content.getWidth() - viewport_.getScrollBarThickness() - 5);
    }
}

void BibliographyOverlay::paint(juce::Graphics& g)
{
    g.fillAll(juce::Colour{0xb8080a0e});
    const auto card = sheet_.getBounds();
    drawPanelCard(g, card, kAccentColour.withAlpha(0.65f));
    auto content = card.reduced(18, 15);
    g.setColour(kTextColour);
    g.setFont(juce::FontOptions(19.0f, juce::Font::bold));
    g.drawText(title_, content.removeFromTop(28).withTrimmedRight(bibliography_ ? 250 : 36),
               juce::Justification::centredLeft, true);
    if (!bibliography_) {
        content.removeFromTop(13);
        for (int i = 0; i < headings_.size(); ++i) {
            g.setColour(kAccentColour);
            g.setFont(juce::FontOptions(13.0f, juce::Font::bold));
            g.drawText(headings_[i], content.removeFromTop(24), juce::Justification::centredLeft);
            auto text = styledText(paragraphs_[i], 14.0f, kTextColour, false);
            juce::TextLayout layout;
            layout.createLayout(text, float(content.getWidth()));
            layout.draw(g, content.removeFromTop(int(std::ceil(layout.getHeight()))).toFloat());
            content.removeFromTop(14);
        }
    }
}

} // namespace ui
