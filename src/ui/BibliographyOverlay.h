#pragma once

#include "HeaderBar.h"

namespace ui {

extern const char kBibliographyMarkdown[];

class BibliographyOverlay final : public juce::Component {
public:
    BibliographyOverlay(AppMenuAction view, const StickworksProcessor::Status&);
    ~BibliographyOverlay() override;

    void open();
    void dismiss();
    std::function<void()> onDismiss;

    void paint(juce::Graphics&) override;
    void resized() override;
    void mouseDown(const juce::MouseEvent&) override;
    bool keyPressed(const juce::KeyPress&) override;

private:
    class Results;
    void filter();

    const AppMenuAction view_;
    const bool bibliography_;
    juce::String title_;
    juce::StringArray headings_, paragraphs_;
    juce::Component sheet_;
    juce::TextButton close_{juce::String::fromUTF8("×")}, copy_{"Copy Markdown"};
    juce::TextEditor search_;
    juce::Label count_;
    std::unique_ptr<Results> results_;
    juce::Viewport viewport_;
};

} // namespace ui
