#include "KitFileStrip.h"

#include "KitFile.h"
#include "KitPresets.h"

namespace ui {

KitFileStrip::KitFileStrip(StickworksProcessor& processor) : processor_(processor)
{
    juce::String tooltip("Puts in a whole kit: every slot's Model and its settings, and the mix bus. Your MIDI notes, the "
                         "master gain and the loop stay as they are.");
    for (const KitPreset& preset : builtInKitPresets()) {
        kits_.addItem(preset.name, kits_.getNumItems() + 1);
        tooltip << "\n\n" << preset.name << ": " << preset.description;
    }
    kits_.setTooltip(tooltip);
    kits_.onChange = [this] { kitPicked(); };
    save_.setTooltip("Saves the kit in a .drumkit file: Models, MIDI notes and every setting.");
    save_.onClick = [this] { chooseFile(true); };
    load_.setTooltip("Loads a .drumkit file. What it doesn't change goes on ringing.");
    load_.onClick = [this] { chooseFile(false); };

    const std::pair<juce::Component*, const char*> children[] = {{&kits_, "kits"}, {&save_, "save_kit"}, {&load_, "load_kit"}};
    for (const auto& [child, id] : children) {
        child->setComponentID(id);
        child->setWantsKeyboardFocus(false);  // the keys belong to the pads
        addAndMakeVisible(child);
    }
    showName();
}

// ---- Presets ----------------------------------------------------------------------------------------------------------------

void KitFileStrip::kitPicked()
{
    const int preset = kits_.getSelectedId() - 1;
    if (preset < 0)
        return;
    error_.clear();
    processor_.loadKitPreset(preset);  // a Model that this build lacks is the slot's own error in the status line
    shownName_.clear();
    showName();
}

void KitFileStrip::refresh()
{
    showName();
}

// With "(edited)" behind its name, a preset is no longer the one selected, so that it can be picked again to undo the
// edits. Only when the name has changed: a ComboBox reports the user's pick later, from the message loop, and putting
// the old text back before that would lose the pick.
void KitFileStrip::showName()
{
    const juce::String& kit = processor_.kitName();
    juce::String name = "Pick a kit";
    if (kit.isNotEmpty())
        name = processor_.kitEdited() ? kit + " (edited)" : kit;
    if (name == shownName_)
        return;
    shownName_ = name;
    kits_.setText(name, juce::dontSendNotification);
}

// ---- Files ------------------------------------------------------------------------------------------------------------------

void KitFileStrip::chooseFile(bool toSave)
{
    const juce::File start = lastFile_ != juce::File()
                                 ? lastFile_
                                 : juce::File::getSpecialLocation(juce::File::userDocumentsDirectory).getChildFile(
                                       juce::String("My Kit") + KitFile::kExtension);
    chooser_ = std::make_unique<juce::FileChooser>(toSave ? "Save the kit" : "Pick a kit to load",
                                                   toSave ? start : start.getParentDirectory(),
                                                   "*" + juce::String(KitFile::kExtension));
    using Browser = juce::FileBrowserComponent;
    const int flags = toSave ? Browser::saveMode | Browser::canSelectFiles | Browser::warnAboutOverwriting
                             : Browser::openMode | Browser::canSelectFiles;
    chooser_->launchAsync(flags, [this, toSave](const juce::FileChooser& chooser) {
        const juce::File file = chooser.getResult();
        if (file == juce::File())
            return;
        if (toSave)
            saveFile(file.hasFileExtension(KitFile::kExtension)
                         ? file
                         : file.getSiblingFile(file.getFileName() + KitFile::kExtension));
        else
            loadFile(file);
    });
}

void KitFileStrip::saveFile(const juce::File& file)
{
    juce::String reason;
    const bool ok = processor_.saveKitToFile(file, reason);
    error_ = ok ? juce::String() : "Could not save " + file.getFileName() + ": " + reason;
    if (ok)
        lastFile_ = file;
    showName();
}

void KitFileStrip::loadFile(const juce::File& file)
{
    juce::String reason;
    const bool ok = processor_.loadKitFromFile(file, reason);
    error_ = ok ? juce::String() : "Could not load " + file.getFileName() + ": " + reason;
    if (ok)
        lastFile_ = file;
    showName();
}

juce::StringArray KitFileStrip::errors() const
{
    return error_.isEmpty() ? juce::StringArray() : juce::StringArray(error_);
}

// ---- Layout -----------------------------------------------------------------------------------------------------------------

void KitFileStrip::resized()
{
    constexpr int gap = 5;
    auto area = getLocalBounds();
    load_.setBounds(area.removeFromRight(48));
    area.removeFromRight(gap);
    save_.setBounds(area.removeFromRight(48));
    area.removeFromRight(gap);
    kits_.setBounds(area);
}

} // namespace ui
