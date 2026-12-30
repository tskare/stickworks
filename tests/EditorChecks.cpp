// dispatch_test's checks of the window (src/PluginEditor.h, src/ui/), without opening one: the editor is built, laid
// out, drawn into images and operated through its own widgets, but never put on the screen. The message loop is run by
// hand, because some of what a widget or an attachment does comes later, as a message: that is where an attachment left
// behind, or bound to the wrong slot, would show.
//
// What can't be seen this way is who gets the keyboard's focus, so the keys are given to the editor's own handlers.

#include "DispatchTest.h"

#include "KitPresets.h"
#include "PluginEditor.h"
#include "ui/MidiFileLoop.h"

#include <CoreFoundation/CoreFoundation.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <tuple>
#include <thread>
#include <vector>

namespace dispatch_test {
namespace {

using drum::Articulation;
using drum::ModelEventType;
using drum::ParamKind;
using P = StickworksProcessor;

// Delivers every message that is waiting: async updates, and the timers that are due.
void deliverMessages()
{
    while (CFRunLoopRunInMode(kCFRunLoopDefaultMode, 0.0, true) == kCFRunLoopRunHandledSource) {
    }
}

// The window, opened and closed as the Standalone does it.
struct Window {
    explicit Window(P& p) : processor(p), editor(dynamic_cast<StickworksEditor*>(p.createEditorAndMakeActive()))
    {
        editor->setVisible(true);  // that puts nothing on the screen: it has no window to be in
    }
    ~Window()
    {
        if (editor != nullptr)
            processor.editorBeingDeleted(editor.get());
        editor.reset();
    }
    P& processor;
    std::unique_ptr<StickworksEditor> editor;
};

juce::Component* findById(juce::Component& parent, const juce::String& id)
{
    for (auto* child : parent.getChildren()) {
        if (child->getComponentID() == id)
            return child;
        if (auto* found = findById(*child, id))
            return found;
    }
    return nullptr;
}

// The widget with this id, or the visible one inside the component with it (a modifier, a CaptionedBox). It must exist.
template <typename Widget>
Widget& widget(juce::Component& window, const juce::String& id)
{
    juce::Component* found = findById(window, id);
    if (auto* w = dynamic_cast<Widget*>(found))
        return *w;
    if (found != nullptr)
        for (auto* child : found->getChildren()) {
            if (!child->isVisible())
                continue;
            if (auto* w = dynamic_cast<Widget*>(child))
                return *w;
            for (auto* grandchild : child->getChildren())
                if (auto* w = dynamic_cast<Widget*>(grandchild))
                    return *w;
        }
    std::printf("[FAIL] the window has no such widget: %s\n", id.toRawUTF8());
    std::exit(1);
}

// Two parameter values that differ by no more than their rounding.
bool near(float a, float b) { return std::fabs(a - b) < 1e-4f; }

juce::String modId(int mod) { return "mod" + juce::String(mod); }
juce::String rowId(int slot) { return juce::String("slot_") + drum::kKitSlots[std::size_t(slot)].id; }

// A press of the left button in the middle of a component, and nothing after it.
void pressAt(juce::Component& target, juce::Point<float> at, int modifiers = juce::ModifierKeys::leftButtonModifier)
{
    const auto now = juce::Time::getCurrentTime();
    target.mouseDown({juce::Desktop::getInstance().getMainMouseSource(), at, modifiers,
                      juce::MouseInputSource::defaultPressure, juce::MouseInputSource::defaultOrientation,
                      juce::MouseInputSource::defaultRotation, juce::MouseInputSource::defaultTiltX,
                      juce::MouseInputSource::defaultTiltY, &target, &target, now, at, now, 1, false});
}
void press(juce::Component& target)
{
    pressAt(target, target.getLocalBounds().toFloat().getCentre());
}

void selectByClick(StickworksEditor& editor, int slot) { press(widget<juce::Button>(editor, rowId(slot))); }

juce::Label& textBox(juce::Slider& slider)
{
    for (auto* child : slider.getChildren())
        if (auto* label = dynamic_cast<juce::Label*>(child); label != nullptr && label->isEditable())
            return *label;
    std::printf("[FAIL] a slider has no text box\n");
    std::exit(1);
}
void type(juce::Slider& slider, const juce::String& text) { textBox(slider).setText(text, juce::sendNotificationSync); }
juce::String shown(juce::Slider& slider) { return textBox(slider).getText(); }

juce::RangedAudioParameter& parameter(P& processor, const juce::String& id)
{
    return *processor.parameters().getParameter(id);
}

// Every parameter's exact value.
std::vector<float> values(P& processor)
{
    std::vector<float> all;
    for (auto* p : processor.getParameters())
        all.push_back(p->getValue());
    return all;
}

// Counts what is written to the parameters, even if it is the value they had.
struct WriteCounter final : juce::AudioProcessorListener {
    explicit WriteCounter(P& p) : processor(p) { processor.addListener(this); }
    ~WriteCounter() override { processor.removeListener(this); }
    void audioProcessorParameterChanged(juce::AudioProcessor*, int, float) override { ++writes; }
    void audioProcessorParameterChangeGestureBegin(juce::AudioProcessor*, int) override { ++writes; }
    void audioProcessorChanged(juce::AudioProcessor*, const ChangeDetails&) override {}
    P& processor;
    std::atomic<int> writes{0};
};

// Writes down the Strikes and Chokes it gets, and rings at `level` from the first Strike on.
struct Recorder final : drum::DrumModel {
    struct Log {
        std::vector<drum::ModelEvent> events;
        std::int64_t blocks = 0;
    };
    explicit Recorder(std::shared_ptr<Log> l) : log(std::move(l)) {}
    void prepare(double, int) override {}
    void reset() override {}
    void render(float* out, int numSamples, std::span<const drum::ModelEvent> events, const drum::ModelParams&) override
    {
        log->events.insert(log->events.end(), events.begin(), events.end());
        ++log->blocks;
        std::fill_n(out, numSamples, 0.0f);
    }
    double lastGpuTimeSeconds() const override { return 0.0; }
    std::shared_ptr<Log> log;
};

// ---- Text --------------------------------------------------------------------------------------------------------------------

void checkModifierText()
{
    bool ok = true;
    int texts = 0;
    for (const auto& info : drum::ModelRegistry::list()) {
        const auto model = drum::ModelRegistry::create(info.id);
        for (const drum::ParamSpec& spec : model->paramSpecs()) {
            if (spec.kind != ParamKind::Float)
                continue;
            for (int i = 0; i <= 200; ++i, ++texts) {
                const juce::String text = ui::modifierText(spec, float(i) / 200.0f);
                const double back = ui::modifierNorm(spec, text);
                // What a value reads as, typed in again, reads the same, and it is the value within 6 % or a thousandth of
                // the range (or half of the last digit of a dB).
                const float value = spec.fromNorm(float(i) / 200.0f), read = spec.fromNorm(float(back));
                const float allowed = std::string_view(spec.unit) == "dB"
                                          ? 0.051f
                                          : std::max(0.06f * std::fabs(value), 1e-3f * (spec.maxValue - spec.minValue));
                const bool same = ui::modifierText(spec, float(back)) == text && std::fabs(read - value) <= allowed;
                const bool plain = !text.startsWith("-0.0 ") && text != "-0.0" && (text == "off" || text.endsWith(spec.unit));
                if (!same || !plain)
                    std::printf("       %s %s: %.3f reads '%s', and that %.4f\n", info.id.c_str(), spec.id, i / 200.0,
                                text.toRawUTF8(), back);
                ok = ok && same && plain;
            }
        }
    }
    check(ok, "every Model's sliders read in their own unit, and what they read can be typed in again (" +
                  std::to_string(texts) + " values)");

    const auto crash = drum::ModelRegistry::create("modal_cymbal_cpu");
    const auto spec = [&crash](const char* id) { return crash->paramSpecs()[std::size_t(drum::findParam(crash->paramSpecs(), id))]; };
    const auto tick = spec("tickLevelDb"), arrival = spec("bloomArrivalMs");
    check(ui::modifierText(tick, 0.0f) == "off" && ui::modifierNorm(tick, "off") == 0.0 &&
              ui::modifierText(tick, tick.defaultNorm) == "0.0 dB" && ui::modifierNorm(tick, "-3 dB") == tick.toNorm(-3.0f) &&
              ui::modifierText(arrival, arrival.toNorm(42.0f)) == "42.0 ms" &&
              ui::modifierNorm(arrival, "42 ms") == arrival.toNorm(42.0f) &&
              ui::modifierNorm(arrival, "42") == arrival.toNorm(42.0f) &&
              ui::modifierNorm(arrival, "1000 ms") == 1.0 && std::isnan(ui::modifierNorm(arrival, "long")) &&
              std::isnan(ui::modifierNorm(arrival, "off")),
          "\"42 ms\" and \"-3 dB\" can be typed, the tick level is \"off\" at its bottom, and other words are no value");
}

// ---- The inspector -----------------------------------------------------------------------------------------------------------------

// Whether the inspector shows this slot's Model: each modifier under its name, with its kind of control and its value,
// and nothing else.
bool showsSpecs(StickworksEditor& editor, P& processor, int slot)
{
    const auto specs = processor.activeParamSpecs(slot);
    bool ok = editor.selectedSlot() == slot;
    for (int i = 0; i < int(drum::kMaxModelMods); ++i) {
        juce::Component& control = *findById(editor, modId(i));
        if (i >= int(specs.size())) {
            ok = ok && !control.isVisible();
            continue;
        }
        const drum::ParamSpec& spec = specs[std::size_t(i)];
        const float norm = parameter(processor, P::slotModId(slot, i)).getValue();
        ok = ok && control.isVisible();
        if (!ok)
            break;
        switch (spec.kind) {
        case ParamKind::Float: {
            auto& slider = widget<juce::Slider>(editor, modId(i));
            ok = slider.getName() == spec.displayName && slider.getTooltip() == spec.tooltip &&
                 textBox(slider).getTooltip() == spec.tooltip && float(slider.getValue()) == norm &&
                 shown(slider) == ui::modifierText(spec, norm) &&
                 float(slider.getDoubleClickReturnValue()) == spec.defaultNorm;
            break;
        }
        case ParamKind::Bool: {
            auto& toggle = widget<juce::ToggleButton>(editor, modId(i));
            ok = toggle.getButtonText() == spec.displayName && toggle.getTooltip() == spec.tooltip &&
                 toggle.getToggleState() == (spec.fromNorm(norm) > 0.5f);
            break;
        }
        case ParamKind::Choice: {
            auto& box = widget<juce::ComboBox>(editor, modId(i));
            ok = box.getNumItems() == spec.choiceCount && box.getTooltip() == spec.tooltip &&
                 box.getSelectedItemIndex() == int(spec.fromNorm(norm)) &&
                 box.getText() == spec.choices[int(spec.fromNorm(norm))];
            break;
        }
        }
        if (!ok)
            std::printf("       slot %d, modifier %s: not shown as it is\n", slot, spec.id);
    }
    auto& models = widget<juce::ComboBox>(editor, "model");
    const auto* info = drum::ModelRegistry::find(processor.requestedModelId(slot));
    return ok && models.getText() == (info != nullptr ? juce::String(info->displayName) : juce::String("Empty (none)"));
}

void checkEveryModel()
{
    Host host;
    host.open({}, {1, 2});
    Window window(host.processor);
    StickworksEditor& editor = *window.editor;
    constexpr int slot = kCrash;
    selectByClick(editor, slot);
    auto& models = widget<juce::ComboBox>(editor, "model");

    bool shownRight = showsSpecs(editor, host.processor, slot), typed = true, toggled = true, picked = true, ties = true;
    int floats = 0, bools = 0, choices = 0;
    for (const auto& info : drum::ModelRegistry::list()) {
        // By its menu, as the user would.
        models.setSelectedId(0, juce::dontSendNotification);
        for (int i = 0; i < models.getNumItems(); ++i)
            if (models.getItemText(i) == juce::String(info.displayName))
                models.setSelectedItemIndex(i);
        deliverMessages();
        shownRight = shownRight && host.processor.requestedModelId(slot) == info.id && showsSpecs(editor, host.processor, slot);

        const auto specs = host.processor.activeParamSpecs(slot);
        for (int i = 0; i < int(specs.size()); ++i) {
            const drum::ParamSpec spec = specs[std::size_t(i)];
            auto& param = parameter(host.processor, P::slotModId(slot, i));
            if (spec.kind == ParamKind::Float) {
                ++floats;
                auto& slider = widget<juce::Slider>(editor, modId(i));
                const float target = spec.fromNorm(0.3f);
                type(slider, juce::String(target, 4) + " " + spec.unit);
                typed = typed && std::fabs(spec.fromNorm(param.getValue()) - target) <= 1e-3f * (spec.maxValue - spec.minValue);
                const float before = param.getValue();
                type(slider, "nonsense");
                typed = typed && param.getValue() == before && shown(slider) == ui::modifierText(spec, before);
                slider.setValue(slider.getDoubleClickReturnValue(), juce::sendNotificationSync);
                typed = typed && param.getValue() == spec.defaultNorm;
            } else if (spec.kind == ParamKind::Bool) {
                ++bools;
                auto& toggle = widget<juce::ToggleButton>(editor, modId(i));
                for (const bool on : {false, true, false}) {
                    toggle.setToggleState(on, juce::sendNotificationSync);
                    toggled = toggled && param.getValue() == (on ? 1.0f : 0.0f);
                }
            } else {
                ++choices;
                auto& box = widget<juce::ComboBox>(editor, modId(i));
                for (int c = spec.choiceCount - 1; c >= 0; --c) {
                    box.setSelectedItemIndex(c);  // reported later, as after a real pick
                    deliverMessages();
                    picked = picked && param.getValue() == spec.toNorm(float(c)) && int(spec.fromNorm(param.getValue())) == c;
                }
                // Automation may set any value. Right between two choices, the box says what the Model plays.
                for (int c = 0; c + 1 < spec.choiceCount; ++c) {
                    param.setValueNotifyingHost((float(c) + 0.5f) / float(spec.choiceCount - 1));
                    ties = ties && box.getSelectedItemIndex() == int(spec.fromNorm(param.getValue()));
                }
            }
        }
    }
    check(shownRight, "every Model, picked from the menu, shows exactly its own modifiers: names, kinds, units, tooltips, "
                      "defaults");
    char text[200];
    std::snprintf(text, sizeof text, "the modifiers write what they show: %d sliders by typing and by their default, %d "
                                     "switches, %d menus by index",
                  floats, bools, choices);
    check(typed && toggled && picked && ties && floats > 50 && bools > 0 && choices > 5, text);

    models.setSelectedId(1);
    deliverMessages();
    check(host.processor.requestedModelId(slot) == "none" && showsSpecs(editor, host.processor, slot),
          "\"Empty (none)\" empties the slot, and no modifier is left");

    // Provisional Drum data says so where the Model is picked, and once it is.
    bool provisional = true;
    int found = 0;
    for (const auto& info : drum::ModelRegistry::list()) {
        juce::String inMenu;
        for (juce::PopupMenu::MenuItemIterator item(*models.getRootMenu()); item.next();)
            if (item.getItem().text == juce::String(info.displayName))
                if (auto* line = dynamic_cast<juce::TooltipClient*>(item.getItem().customComponent.get()))
                    inMenu = line->getTooltip();
        provisional = provisional && inMenu == juce::String(info.description);
        if (juce::String(info.description).contains("provisional")) {
            ++found;
            host.processor.selectModel(slot, info.id);
            editor.refresh();
            provisional = provisional && models.getTooltip().contains("provisional");
        }
    }
    check(provisional && found >= 4, "each line of the Model menu has the registry's description as its tooltip, and the " +
                                         std::to_string(found) + " Models with provisional Drum data say so there");

    // Matching Models first.
    bool sorted = true;
    for (const int s : {kKick, kHat, kCrash, kCowbell}) {
        editor.selectSlot(s);
        bool others = false;
        for (int i = 1; i < models.getNumItems(); ++i) {
            const auto& info = drum::ModelRegistry::list()[std::size_t(models.getItemId(i) - 2)];
            const bool matches = info.category == drum::kKitSlots[std::size_t(s)].category;
            sorted = sorted && !(matches && others) && models.getItemText(i) == juce::String(info.displayName);
            others = others || !matches;
        }
        sorted = sorted && others && models.getNumItems() == 1 + int(drum::ModelRegistry::list().size());
    }
    check(sorted, "the menu lists every Model for every slot, with the ones for its kind first");
}

// Moves every parameter to a place no control would put it, so that writing back what a widget shows would tell.
void scatterParameters(P& processor, std::mt19937& random)
{
    std::uniform_real_distribution<float> anywhere(0.01f, 0.99f);
    for (auto* p : processor.getParameters())
        if (static_cast<juce::AudioProcessorParameterWithID*>(p)->paramID != P::kLoopPlayingId)
            p->setValueNotifyingHost(anywhere(random));
}

void checkNothingWritten()
{
    Host host;
    host.start({2, 2});
    // Every kind of modifier in every kind of slot: the default kit, and the rest of the Models in the empty slots.
    int next = 5;
    for (const auto& info : drum::ModelRegistry::list())
        if (next < drum::kTotalKitSlots) {
            if (host.processor.requestedModelId(next) == "none")
                host.processor.selectModel(next, info.id);
            ++next;
        }
    std::mt19937 random(4);
    scatterParameters(host.processor, random);
    Stereo out;
    host.run(4, out);

    const auto before = values(host.processor);
    const float pedal = host.processor.hatPedalPosition();
    std::vector<std::string> models;
    for (int s = 0; s < drum::kTotalKitSlots; ++s)
        models.emplace_back(host.processor.requestedModelId(s));
    int written = -1;
    bool shownRight = true;
    {
        WriteCounter counter(host.processor);
        for (int round = 0; round < 3; ++round) {
            Window window(host.processor);
            window.editor->setSize(960 + 200 * round, 600 + 100 * round);
            for (int s = 0; s < drum::kTotalKitSlots; ++s) {
                selectByClick(*window.editor, s);
                deliverMessages();
                window.editor->refresh();
                shownRight = shownRight && showsSpecs(*window.editor, host.processor, s);
                host.run(1, out);
            }
        }
        deliverMessages();
        written = counter.writes;
    }
    bool sameModels = true;
    for (int s = 0; s < drum::kTotalKitSlots; ++s)
        sameModels = sameModels && host.processor.requestedModelId(s) == models[std::size_t(s)];
    check(written == 0 && values(host.processor) == before && sameModels && shownRight &&
              host.processor.hatPedalPosition() == pedal && host.processor.requestedDispatch() == P::Dispatch{2, 2} &&
              host.processor.status().droppedEvents == 0,
          "opening the window, selecting every slot, resizing and closing it, three times, writes none of the " +
              std::to_string(before.size()) + " parameters, wherever they stand");

    // A Model's change writes its own slot's modifiers, and nothing else.
    Window window(host.processor);
    const auto start = values(host.processor);
    selectByClick(*window.editor, kSnare);
    auto& box = widget<juce::ComboBox>(*window.editor, "model");
    box.setSelectedId(2 + int(drum::ModelRegistry::find("wg1d_perc") - drum::ModelRegistry::list().data()));
    deliverMessages();
    bool ok = host.processor.requestedModelId(kSnare) == "wg1d_perc" && showsSpecs(*window.editor, host.processor, kSnare);
    const auto after = values(host.processor);
    const auto specs = host.processor.activeParamSpecs(kSnare);
    for (std::size_t i = 0; i < after.size(); ++i) {
        const juce::String id = static_cast<juce::AudioProcessorParameterWithID*>(host.processor.getParameters()[int(i)])->paramID;
        const int mod = id.startsWith("shell_1_mod") ? id.getTrailingIntValue() : 99;
        ok = ok && after[i] == (mod < int(specs.size()) ? specs[std::size_t(mod)].defaultNorm : start[i]);
    }
    check(ok, "picking a Model puts that slot's modifiers at the new Model's defaults, and leaves every other parameter");
}

// Slots and Models change at random while the audio runs and another thread moves the selected slot's parameters.
void checkSwitching()
{
    Host host;
    host.blockSize = 128;
    host.start({2, 2});
    Window window(host.processor);
    StickworksEditor& editor = *window.editor;

    std::atomic<bool> stop{false};
    std::atomic<int> selected{0};
    std::atomic<std::uint64_t> moves{0};
    std::thread audio([&] {
        juce::AudioBuffer<float> buffer(2, host.blockSize);
        juce::MidiBuffer midi;
        while (!stop) {
            host.processor.processBlock(buffer, midi);
            std::this_thread::sleep_for(std::chrono::microseconds(300));
        }
    });
    std::thread automation([&] {
        std::mt19937 random(11);
        std::uniform_real_distribution<float> anywhere(0.0f, 1.0f);
        const char* suffixes[] = {"gain", "pan", "tune", "decay", "mute", "solo"};
        while (!stop) {
            const int slot = selected;
            const auto pick = random() % 16;
            const juce::String id = pick < 6 ? P::slotParamId(slot, suffixes[pick])
                                    : pick < 14 ? P::slotModId(slot, int(pick) - 6)
                                    : pick == 14 ? juce::String(P::kLoopPatternId)
                                                 : juce::String(P::kMasterGainId);
            parameter(host.processor, id).setValueNotifyingHost(anywhere(random));
            ++moves;
            if (moves % 32 == 0)
                std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
    });

    std::mt19937 random(7);
    const auto models = drum::ModelRegistry::list();
    auto& box = widget<juce::ComboBox>(editor, "model");
    constexpr int kSwitches = 1000;
    int slots = 0, byMenu = 0, behind = 0, wrong = 0;
    for (int n = 0; n < kSwitches; ++n) {
        const int slot = editor.selectedSlot();
        switch (random() % 4) {
        case 0:
        case 1: {
            const int to = int(random() % unsigned(drum::kTotalKitSlots));
            selected = to;
            selectByClick(editor, to);
            ++slots;
            break;
        }
        case 2:  // the user's pick, which arrives as a message
            box.setSelectedItemIndex(int(random() % unsigned(box.getNumItems())));
            ++byMenu;
            break;
        default:  // behind the window's back, as a loaded state does it
            host.processor.selectModel(slot, random() % 5 == 0 ? "none" : models[random() % models.size()].id);
            ++behind;
            break;
        }
        if (random() % 4 == 0)
            press(widget<juce::Button>(editor, "strike"));
        if (random() % 3 != 0)
            deliverMessages();
        if (random() % 3 != 0)
            editor.refresh();
        host.processor.deleteRetiredModels();

        // Which controls there are doesn't depend on where the other thread has just put them.
        deliverMessages();
        editor.refresh();
        const auto specs = host.processor.activeParamSpecs(editor.selectedSlot());
        for (int i = 0; i < int(drum::kMaxModelMods); ++i)
            if (findById(editor, modId(i))->isVisible() != (i < int(specs.size())))
                ++wrong;
    }
    stop = true;
    audio.join();
    automation.join();
    deliverMessages();
    editor.refresh();
    char text[260];
    std::snprintf(text, sizeof text,
                  "%d random switches (%d slots, %d Models by menu, %d behind the window's back) while another thread "
                  "moves the selected slot's parameters and the audio runs: always the right controls, and at the end the "
                  "right values",
                  kSwitches, slots, byMenu, behind);
    check(wrong == 0 && showsSpecs(editor, host.processor, editor.selectedSlot()) && moves > 10000, text);

    // The rest of the parameters are the selected slot's too: a control left on another slot would write there.
    bool ok = true;
    std::uniform_real_distribution<float> anywhere(0.05f, 0.95f);
    for (int s = 0; s < drum::kTotalKitSlots; ++s) {
        selectByClick(editor, s);
        const auto before = values(host.processor);
        for (const char* suffix : {"gain", "pan", "tune", "decay"}) {
            auto& param = parameter(host.processor, P::slotParamId(s, suffix));
            auto& slider = widget<juce::Slider>(editor, suffix);
            const float norm = anywhere(random);
            slider.setValue(double(param.convertFrom0to1(norm)), juce::sendNotificationSync);
            ok = ok && std::fabs(param.getValue() - norm) < 1e-4f && shown(slider) == param.getCurrentValueAsText();
        }
        const auto after = values(host.processor);
        ok = ok && std::inner_product(before.begin(), before.end(), after.begin(), 0, std::plus<>(),
                                      [](float a, float b) { return a != b ? 1 : 0; }) == 4;
    }
    check(ok, "each slot's Gain, Pan, Tune and Decay write that slot's parameters, and only them");
}

void checkLoadedState()
{
    // The window is open while a state brings other Models, one of which this build lacks.
    Host other;
    other.open({{kKick, "wg1d_perc"}, {kCrash, "modal_ride_cpu"}, {5, "cowbell_modal"}}, {2, 3});
    other.set(P::kLoopPatternId, 3.0f);
    other.set(P::slotModId(kKick, 1), 0.77f);
    juce::MemoryBlock state;
    other.processor.getStateInformation(state);
    auto xml = juce::AudioProcessor::getXmlFromBinary(state.getData(), int(state.getSize()));
    xml->getChildByName("KIT")->getChildByAttribute("id", "aux_1")->setAttribute("model", "theremin");
    juce::AudioProcessor::copyXmlToBinary(*xml, state);

    Host host;
    host.start({2, 2});
    Window window(host.processor);
    StickworksEditor& editor = *window.editor;
    host.processor.setStateInformation(state.getData(), int(state.getSize()));
    deliverMessages();
    editor.refresh();
    bool ok = showsSpecs(editor, host.processor, kKick) &&
              shown(widget<juce::Slider>(editor, modId(1))) == ui::modifierText(host.processor.activeParamSpecs(kKick)[1], 0.77f) &&
              findById(editor, "pad_shell_5")->isVisible() && !findById(editor, "pad_snare")->isEnabled() &&
              widget<juce::ComboBox>(editor, "pattern").getSelectedId() == 4 &&
              widget<juce::ComboBox>(editor, "dispatch").getSelectedId() == 4;
    for (int s = 0; s < drum::kTotalKitSlots; ++s) {
        selectByClick(editor, s);
        ok = ok && (s == kCowbell + 1 || showsSpecs(editor, host.processor, s));
    }
    selectByClick(editor, kCowbell + 1);
    const juce::String missing = widget<juce::ComboBox>(editor, "model").getText();
    const juce::String error = widget<juce::Label>(editor, "status_errors").getText();
    check(ok && missing == "Missing: theremin" && error.startsWith("Aux 2: unknown model id 'theremin'"),
          "a state loaded while the window is open shows at once: Models, modifiers, pads, menus, and the Model that this "
          "build lacks");
}

// ---- Pads and keys -------------------------------------------------------------------------------------------------------------------

struct Played {
    Host host;
    std::array<std::shared_ptr<Recorder::Log>, std::size_t(drum::kTotalKitSlots)> logs;
    Stereo out;
    Played()
    {
        host.open({}, {1, 2});
        for (int s = 0; s < drum::kTotalKitSlots; ++s) {
            logs[std::size_t(s)] = std::make_shared<Recorder::Log>();
            host.processor.installModel(s, "sine", std::make_unique<Recorder>(logs[std::size_t(s)]));
        }
        host.run(1, out);
    }
    // The next block's events, as "slot:type:articulation" with their sample and value.
    std::string next()
    {
        host.run(1, out);
        std::string text;
        for (int s = 0; s < drum::kTotalKitSlots; ++s) {
            for (const auto& e : logs[std::size_t(s)]->events) {
                char line[64];
                std::snprintf(line, sizeof line, "%s%d:%d:%d@%d=%.2f", text.empty() ? "" : " ", s, int(e.type),
                              int(e.articulation), e.sampleOffset, double(e.velocity));
                text += line;
            }
            logs[std::size_t(s)]->events.clear();
        }
        return text;
    }
};

std::string strikeOn(int slot, Articulation articulation, double velocity)
{
    char line[64];
    std::snprintf(line, sizeof line, "%d:%d:%d@0=%.2f", slot, int(ModelEventType::Strike), int(articulation), velocity);
    return line;
}

void checkPads()
{
    Played kit;
    Window window(kit.host.processor);
    StickworksEditor& editor = *window.editor;
    kit.host.set(P::kVelocityId, 0.6f);

    // Written out here, not read from the window's own table.
    struct Wanted {
        const char* pad;
        int key;
        int slot;
        Articulation articulation;
    };
    const Wanted table[] = {
        {"kick", 'A', kKick, Articulation::Default},        {"snare", 'S', kSnare, Articulation::Center},
        {"rim", 'W', kSnare, Articulation::Rimshot},        {"xstick", 'E', kSnare, Articulation::CrossStick},
        {"tom_hi", 'D', 2, Articulation::Default},          {"tom_mid", 'F', 3, Articulation::Default},
        {"tom_floor", 'G', 4, Articulation::Default},       {"hat_closed", 'H', kHat, Articulation::Closed},
        {"hat_open", 'U', kHat, Articulation::Open},        {"hat_chick", 'J', kHat, Articulation::PedalChick},
        {"crash_1", 'K', kCrash, Articulation::Default},    {"crash_2", 'I', kCrash2, Articulation::Default},
        {"ride", 'L', kRide, Articulation::Bow},            {"bell", 'O', kRide, Articulation::Bell},
        {"cowbell", ';', kCowbell, Articulation::Default},  {"shell_5", '1', 5, Articulation::Default},
        {"shell_9", '5', 9, Articulation::Default},         {"cym_3", '6', kCrash + 3, Articulation::Default},
        {"cym_7", '0', kCrash + 7, Articulation::Default},
    };
    bool byMouse = true, byKey = true, once = true;
    for (const Wanted& w : table) {
        const std::string wanted = strikeOn(w.slot, w.articulation, 0.6);
        press(*findById(editor, juce::String("pad_") + w.pad));
        byMouse = byMouse && kit.next() == strikeOn(w.slot, w.articulation, 0.55) && kit.next().empty();

        const juce::KeyPress key(w.key, juce::ModifierKeys(), juce::juce_wchar(std::tolower(w.key)));
        editor.keyStateChanged(true);
        byKey = byKey && editor.keyPressed(key) && kit.next() == wanted;
        for (int repeat = 0; repeat < 10; ++repeat) {
            editor.keyStateChanged(true);
            once = once && editor.keyPressed(key);  // taken, or macOS would beep
        }
        once = once && kit.next().empty();
        editor.keyStateChanged(false);
        once = once && editor.keyPressed(key) && kit.next() == wanted;
        editor.keyStateChanged(false);
    }
    check(byMouse, "every pad Strikes its slot with its articulation and centre-click velocity at sample 0");

    auto& crashPad = *findById(editor, "pad_crash_1");
    const auto centre = crashPad.getLocalBounds().toFloat().getCentre();
    bool positionVelocity = true;
    for (const auto& [y, velocity] : {std::pair{float(crashPad.getHeight() - 4), 0.10},
                                     std::pair{centre.y, 0.55}, std::pair{4.0f, 1.0}}) {
        pressAt(crashPad, {centre.x, y});
        positionVelocity = kit.next() == strikeOn(kCrash, Articulation::Default, velocity) && positionVelocity;
    }
    pressAt(crashPad, centre, juce::ModifierKeys::leftButtonModifier | juce::ModifierKeys::altModifier);
    check(positionVelocity && kit.next().starts_with("11:1:") && kit.next().empty(),
          "pad clicks range from ghost note to full Strike, and Alt+Click sends only a Choke");
    check(byKey && once, "every pad's key does the same, once per press however long it is held");

    // Two keys at once, and what isn't a pad's.
    editor.keyPressed({'a', {}, 'a'});
    editor.keyPressed({'K', {}, 'k'});
    bool ok = kit.next() == strikeOn(kKick, Articulation::Default, 0.6) + " " + strikeOn(kCrash, Articulation::Default, 0.6);
    editor.keyStateChanged(false);
    for (const int modifier : {int(juce::ModifierKeys::commandModifier), int(juce::ModifierKeys::ctrlModifier),
                               int(juce::ModifierKeys::altModifier)})
        ok = ok && !editor.keyPressed({'S', modifier, 's'});
    for (const int key : {int('Z'), int(juce::KeyPress::spaceKey), int(juce::KeyPress::returnKey), int('/')})
        ok = ok && !editor.keyPressed({key, {}, 0});
    check(ok && kit.next().empty(), "two pads can be played together; shortcuts such as Cmd-S and other keys play nothing");

    // The text boxes keep their keys to themselves: they are the ones that get them, and the only other way in is a key
    // a text box has no use for, which reaches the window while the box has the focus.
    juce::TextEditor box;
    editor.addAndMakeVisible(box);
    ok = box.keyPressed({'s', {}, 's'}) && box.getText() == "s" && kit.next().empty() &&
         dynamic_cast<juce::TextInputTarget*>(static_cast<juce::Component*>(&box)) != nullptr;
    editor.removeChildComponent(&box);
    check(ok, "a letter typed in a text box stays there");

    // Playing never moves the pedal, and never changes what is being edited.
    check(kit.host.processor.hatPedalPosition() < 0.0f && editor.selectedSlot() == kKick,
          "the hi-hat's pads leave the pedal alone, and no pad changes the selection");

    // The inspector's buttons, and a slot without a Model.
    selectByClick(editor, kRide);
    press(widget<juce::Button>(editor, "strike"));
    ok = kit.next() == strikeOn(kRide, Articulation::Default, 0.6);
    press(widget<juce::Button>(editor, "choke"));
    ok = ok && kit.next().substr(0, 5) == "12:1:";
    kit.host.processor.selectModel(kKick, "none");
    kit.host.processor.selectModel(6, "none");
    editor.refresh();
    selectByClick(editor, kKick);
    press(*findById(editor, "pad_kick"));
    press(widget<juce::Button>(editor, "strike"));
    ok = ok && editor.keyPressed({'A', {}, 'a'}) && kit.next().empty() && !findById(editor, "pad_shell_6")->isVisible();
    ok = ok && editor.keyPressed({'2', {}, '2'}) && kit.next() == strikeOn(7, Articulation::Default, 0.6);
    check(ok, "Strike and Choke go to the selected slot; an empty one has no Strike, and its extra pad goes");
}

bool pickAppMenu(StickworksEditor& editor, ui::AppMenuAction action)
{
    widget<juce::TextButton>(editor, "app_menu").triggerClick();
    deliverMessages();
    if (auto* popup = juce::Component::getCurrentlyModalComponent()) {
        popup->exitModalState(int(action));
        deliverMessages();
        return true;
    }
    return false;
}

void checkRightClickProperties()
{
    Played kit;
    Window window(kit.host.processor);
    auto& editor = *window.editor;
    // CallOutBox takes focus on launch, so the editor needs a peer for this test.
    editor.setAlpha(0.0f);
    editor.addToDesktop(juce::ComponentPeer::windowIsTemporary | juce::ComponentPeer::windowIgnoresMouseClicks |
                        juce::ComponentPeer::windowIgnoresKeyPresses);
    kit.host.processor.selectModel(kSnare, "none");
    editor.refresh();
    const auto before = values(kit.host.processor);
    WriteCounter writes(kit.host.processor);

    const auto openFromPad = [&](const char* id, int slot, bool enabled, int modifiers) {
        auto* pad = findById(editor, id);
        const auto point = editor.getLocalArea(pad, pad->getLocalBounds()).getCentre();
        auto* target = editor.getComponentAt(point);
        if (target == nullptr)
            return false;
        const bool hit = enabled ? target == pad : target == pad->getParentComponent();
        pressAt(*target, target->getLocalPoint(&editor, point).toFloat(), modifiers);
        auto* box = findById(editor, "drum_properties");
        return pad->isEnabled() == enabled && hit && editor.selectedSlot() == slot &&
               box != nullptr && box->isVisible() &&
               widget<juce::ComboBox>(*box, "quick_model").getText().isNotEmpty() &&
               kit.next().empty();
    };
    constexpr int right = juce::ModifierKeys::rightButtonModifier;
    constexpr int ctrlClick = juce::ModifierKeys::ctrlModifier | juce::ModifierKeys::leftButtonModifier;
    bool ok = openFromPad("pad_crash_1", kCrash, true, right);
    if (auto* box = findById(editor, "drum_properties"))
        ok = box->keyPressed(juce::KeyPress(juce::KeyPress::escapeKey)) && ok;
    deliverMessages();
    ok = findById(editor, "drum_properties") == nullptr && ok;

    ok = openFromPad("pad_snare", kSnare, false, ctrlClick) && ok;
    if (auto* box = findById(editor, "drum_properties"))
        widget<juce::TextButton>(*box, "quick_close").triggerClick();
    deliverMessages();
    ok = findById(editor, "drum_properties") == nullptr && before == values(kit.host.processor) && writes.writes == 0 && ok;
    check(ok, "right-click on a populated pad and Ctrl+Click on an empty pad open and dismiss properties without a Strike or a parameter write");

    auto& row = widget<juce::Button>(editor, rowId(kRide));
    pressAt(row, row.getLocalBounds().toFloat().getCentre(), right);
    auto* menu = juce::Component::getCurrentlyModalComponent();
    ok = editor.selectedSlot() == kRide && menu != nullptr;
    if (menu != nullptr)
        menu->exitModalState(0);
    deliverMessages();
    check(ok && writes.writes == 0 && kit.next().empty(), "right-clicking a slot row selects it and opens its context menu");

    openFromPad("pad_crash_1", kCrash, true, right);
    if (auto* box = findById(editor, "drum_properties")) {
        auto& pan = widget<juce::Slider>(*box, "quick_pan");
        pan.setValue(0.25, juce::sendNotificationSync);
        ok = near(kit.host.get(P::slotParamId(kCrash, "pan")), 0.25f);
        widget<juce::TextButton>(*box, "quick_reset").triggerClick();
        deliverMessages();
        ok = ok && near(kit.host.get(P::slotParamId(kCrash, "pan")), drum::kKitSlots[kCrash].defaultPan);
        widget<juce::ComboBox>(*box, "quick_model").setSelectedId(1, juce::sendNotificationSync);
        editor.refresh();
        ok = ok && kit.host.processor.requestedModelId(kCrash) == "none" &&
             widget<juce::ComboBox>(editor, "model").getText() == "Empty (none)";
    } else {
        ok = false;
    }
    kit.host.processor.editorBeingDeleted(window.editor.get());
    window.editor.reset();
    deliverMessages();
    check(ok && juce::Component::getCurrentlyModalComponent() == nullptr,
          "Quick Properties edits the slot, updates the Inspector, and releases its callout when the editor closes");
}

void checkMenuLifetime()
{
    Host host;
    for (const bool appMenu : {true, false}) {
        Window window(host.processor);
        auto& editor = *window.editor;
        if (appMenu) {
            widget<juce::TextButton>(editor, "app_menu").triggerClick();
            deliverMessages();
        } else {
            auto& row = widget<juce::Button>(editor, rowId(kCrash));
            pressAt(row, row.getLocalBounds().toFloat().getCentre(), juce::ModifierKeys::rightButtonModifier);
        }
        juce::Component::SafePointer<juce::Component> menu(juce::Component::getCurrentlyModalComponent());
        const bool opened = menu != nullptr;
        host.processor.editorBeingDeleted(window.editor.get());
        window.editor.reset();
        if (menu != nullptr)
            menu->exitModalState(0);
        deliverMessages();
        check(opened && menu == nullptr, appMenu ? "closing the editor with the app menu open releases the menu"
                                                : "closing the editor with the slot menu open releases the menu");
    }
}

void checkModelDiscovery()
{
    Host host;
    host.start({1, 2});
    auto& processor = host.processor;
    processor.selectModel(kCrash, "modal_cymbal_cpu");
    Window window(processor);
    auto& editor = *window.editor;
    editor.selectSlot(kCrash);
    auto& box = widget<juce::ComboBox>(editor, "model");
    const auto runButton = [&](const char* id) {
        widget<juce::TextButton>(editor, id).triggerClick();
        deliverMessages();
        editor.refresh();
    };
    bool ok = box.getText() == "Crash (CPU)";
    const int mods = int(processor.activeParamSpecs(kCrash).size());
    for (int i = 0; i < mods; ++i)
        host.set(P::slotModId(kCrash, i), 0.1f * float(i + 1));
    const auto original = values(processor);
    auto& device = widget<juce::TextButton>(editor, "model_gpu_toggle");
    ok = ok && device.isVisible() && device.getButtonText() == "CPU";
    runButton("model_gpu_toggle");
    ok = ok && processor.requestedModelId(kCrash) == "modal_cymbal" && device.getButtonText() == "GPU" &&
         values(processor) == original;
    runButton("model_gpu_toggle");
    check(ok && processor.requestedModelId(kCrash) == "modal_cymbal_cpu" &&
          device.getButtonText() == "CPU" && values(processor) == original,
          "the CPU/GPU switch changes the crash Model in both directions and preserves every parameter");

    ok = false;
    for (int i = 0; i < box.getNumItems(); ++i)
        if (box.getItemText(i) == "Crash (Bilbao SAV)") {
            box.setSelectedItemIndex(i, juce::sendNotificationSync);
            ok = processor.requestedModelId(kCrash) == "modal_cymbal_sav" && !device.isVisible();
        }
    const int savIndex = box.getSelectedItemIndex();
    runButton("model_next");
    ok = ok && box.getSelectedItemIndex() == savIndex + 1;
    runButton("model_prev");
    ok = ok && box.getSelectedItemIndex() == savIndex && processor.requestedModelId(kCrash) == "modal_cymbal_sav";
    box.setSelectedItemIndex(0, juce::sendNotificationSync);
    runButton("model_prev");
    ok = ok && box.getSelectedItemIndex() == box.getNumItems() - 1;
    runButton("model_next");
    check(ok && box.getSelectedItemIndex() == 0 && processor.requestedModelId(kCrash) == "none",
          "Bilbao SAV is selectable by name, and the Model steppers move in both directions and wrap");
}

// ---- Loop, pedal, dispatch -------------------------------------------------------------------------------------------------------------

void checkTransport()
{
    Played kit;
    Host& host = kit.host;
    Window window(host.processor);
    StickworksEditor& editor = *window.editor;
    auto& pattern = widget<juce::ComboBox>(editor, "pattern");
    auto& play = widget<juce::TextButton>(editor, "play");
    const auto step = [&] {
        host.run(1, kit.out);
        deliverMessages();
        editor.refresh();
    };

    bool ok = play.getButtonText() == "Play" && pattern.getNumItems() == 6 && !pattern.isItemEnabled(6);
    pattern.setSelectedId(3);  // the pick is reported later, and the timer comes first
    editor.refresh();
    deliverMessages();
    const auto& jazz = drum::builtInLoopPatterns()[2];
    ok = ok && pattern.getSelectedId() == 3 && host.get(P::kLoopPatternId) == 2.0f &&
         std::fabs(host.get(P::kLoopBpmId) - float(jazz.defaultBpm)) < 1e-3f &&
         std::fabs(host.get(P::kLoopSwingId) - float(jazz.defaultSwing)) < 1e-5f;
    step();
    ok = ok && shown(widget<juce::Slider>(editor, "swing")) ==
                   juce::String(juce::roundToInt(100.0 * jazz.defaultSwing)) + " %";
    check(ok, "picking a pattern brings its tempo and swing, even if the window refreshes before the pick arrives");

    press(play);
    kit.next();
    step();
    std::size_t strikes = 0;
    for (int b = 0; b < 400; ++b) {
        host.run(1, kit.out);
        for (const auto& log : kit.logs)
            strikes += log->events.size();
        kit.next();
    }
    ok = host.get(P::kLoopPlayingId) == 1.0f && play.getButtonText() == "Stop" && strikes > 5;
    type(widget<juce::Slider>(editor, "bpm"), "90");
    type(widget<juce::Slider>(editor, "swing"), "35");
    ok = ok && std::fabs(host.get(P::kLoopBpmId) - 90.0f) < 1e-3f && std::fabs(host.get(P::kLoopSwingId) - 0.35f) < 1e-5f &&
         shown(widget<juce::Slider>(editor, "swing")) == "35 %";
    type(widget<juce::Slider>(editor, "bpm"), "fast");
    ok = ok && std::fabs(host.get(P::kLoopBpmId) - 90.0f) < 1e-3f;
    press(play);
    step();
    kit.next();
    strikes = 0;
    for (int b = 0; b < 200; ++b) {
        host.run(1, kit.out);
        for (const auto& log : kit.logs)
            strikes += std::size_t(std::count_if(log->events.begin(), log->events.end(),
                                                 [](const auto& e) { return e.type == ModelEventType::Strike; }));
    }
    check(ok && host.get(P::kLoopPlayingId) == 0.0f && play.getButtonText() == "Play" && strikes == 0,
          "Play and Stop start and stop the loop; its tempo and swing can be typed while it plays");
}

void checkPedal()
{
    Host host;
    host.start({1, 2});
    Window window(host.processor);
    StickworksEditor& editor = *window.editor;
    Stereo out;
    auto& pedal = widget<juce::Slider>(editor, "pedal");
    auto& none = widget<juce::Button>(editor, "no_pedal");
    const auto step = [&](const juce::MidiBuffer& midi = {}) {
        host.run(midi, out);
        deliverMessages();
        editor.refresh();
    };
    const auto cc4 = [](int value) {
        juce::MidiBuffer midi;
        midi.addEvent(juce::MidiMessage::controllerEvent(10, 4, value), 0);
        return midi;
    };

    step();
    bool ok = shown(pedal) == "no pedal" && !none.isEnabled() && host.processor.hatPedalPosition() < 0.0f;
    check(ok, "without a pedal the slider says so, and showing it brings none in");

    pedal.setValue(0.4, juce::sendNotificationSync);
    step();
    ok = shown(pedal) == "40 % open" && none.isEnabled() && near(host.processor.hatPedalPosition(), 0.4f) &&
         near(host.get(P::kHatPedalId), 0.4f);
    step(cc4(127));
    ok = ok && shown(pedal) == "closed" && pedal.getValue() == 0.0 && near(host.get(P::kHatPedalId), 0.4f);
    step(cc4(0));
    ok = ok && shown(pedal) == "open" && pedal.getValue() == 1.0;
    pedal.setValue(0.4, juce::sendNotificationSync);  // where the parameter still is
    step();
    ok = ok && near(host.processor.hatPedalPosition(), 0.4f);
    type(pedal, "closed");
    step();
    ok = ok && host.processor.hatPedalPosition() == 0.0f;
    type(pedal, "75");
    step();
    check(ok && near(host.processor.hatPedalPosition(), 0.75f) && shown(pedal) == "75 % open",
          "the pedal slider moves the pedal and follows a MIDI pedal, which it never argues with");

    none.onClick();
    step();
    ok = shown(pedal) == "no pedal" && !none.isEnabled() && host.processor.hatPedalPosition() < 0.0f &&
         host.get(P::kHatPedalId) == 0.0f;
    for (int i = 0; i < 5; ++i)
        step();
    ok = ok && host.processor.hatPedalPosition() < 0.0f;
    juce::MemoryBlock state;
    host.processor.getStateInformation(state);
    Host again;
    again.processor.setStateInformation(state.getData(), int(state.getSize()));
    again.start({1, 2});
    again.run(3, out);
    ok = ok && again.processor.hatPedalPosition() < 0.0f;
    step(cc4(0));
    ok = ok && shown(pedal) == "open";
    none.onClick();
    step();
    check(ok && host.processor.hatPedalPosition() < 0.0f,
          "\"No Pedal\" takes away a pedal of the slider's or of MIDI's, and it is still gone after saving and loading");
}

void checkMixBusStrip()
{
    Host host;
    host.start({1, 2});
    Window window(host.processor);
    StickworksEditor& editor = *window.editor;
    bool ok = true;
    for (const auto& [id, parameterId, atFirst] :
         {std::tuple{"overhead", P::kOverheadLevelId, "35 %"}, std::tuple{"room", P::kRoomLevelId, "25 %"},
          std::tuple{"room_size", P::kRoomSizeId, "55 %"}, std::tuple{"bus_comp", P::kBusCompAmountId, "35 %"},
          std::tuple{"bleed", P::kSympatheticBleedId, "30 %"}}) {
        auto& slider = widget<juce::Slider>(editor, id);
        ok = ok && shown(slider) == atFirst && slider.getTooltip().isNotEmpty();
        slider.setValue(0.8, juce::sendNotificationSync);
        ok = ok && near(host.get(parameterId), 0.8f) && shown(slider) == "80 %";
        type(slider, "12");
        ok = ok && near(host.get(parameterId), 0.12f) && shown(slider) == "12 %";
        type(slider, "loud");
        ok = ok && near(host.get(parameterId), 0.12f) && shown(slider) == "12 %";
        host.set(parameterId, 1.0f);
        deliverMessages();
        ok = ok && shown(slider) == "100 %";
    }
    auto& dry = widget<juce::Button>(editor, "dry_bypass");
    ok = ok && !dry.getToggleState();
    dry.setToggleState(true, juce::sendNotificationSync);
    ok = ok && host.get(P::kDryBypassId) == 1.0f;
    host.set(P::kDryBypassId, 0.0f);
    deliverMessages();
    check(ok && !dry.getToggleState(), "the mix bus's sliders and its bypass show and move their parameters, in per cent, and "
                                       "take typed numbers but no words");
}

void checkDispatchMenu()
{
    Host host;
    host.start({2, 2});
    Window window(host.processor);
    StickworksEditor& editor = *window.editor;
    auto& dispatch = widget<juce::ComboBox>(editor, "dispatch");
    bool ok = dispatch.getSelectedId() == 3 && dispatch.getText() == "Step 2: 2 blocks, 10.7 ms";
    dispatch.setSelectedId(1);
    editor.refresh();
    deliverMessages();
    ok = ok && host.processor.requestedDispatch().step == 1 && host.processor.dispatchNeedsRestart();
    dispatch.setSelectedId(5);
    deliverMessages();
    ok = ok && host.processor.requestedDispatch() == P::Dispatch{2, 4};
    host.blockSize = 512;
    host.start(host.processor.requestedDispatch());
    editor.refresh();
    ok = ok && dispatch.getText() == "Step 2: 4 blocks, 42.7 ms" &&
         widget<juce::Label>(editor, "status_device").getText().contains("512-sample blocks");
    check(ok, "the dispatch menu requests what it says, with the time it adds at the device's block size");

    // The filler's state belongs to the app, and a window opened later shows it.
    auto& busy = widget<juce::ToggleButton>(editor, "keep_busy");
    busy.setToggleState(true, juce::sendNotificationSync);
    ok = host.processor.keepBusy();
    host.processor.editorBeingDeleted(window.editor.get());
    window.editor.reset();
    window.editor.reset(dynamic_cast<StickworksEditor*>(host.processor.createEditorAndMakeActive()));
    auto& reopened = widget<juce::ToggleButton>(*window.editor, "keep_busy");
    ok = ok && reopened.getToggleState();
    reopened.setToggleState(false, juce::sendNotificationSync);
    check(ok && !host.processor.keepBusy(), "GPU keep-busy still shows as on in a window opened after it was switched on");
}

void checkMidiFile()
{
    // Two bars of 3/4 at 87 BPM: channel 10 has the drums, channel 1 something else, and the last note is let go late.
    const auto message = [](juce::MidiMessage m, double beat) { return m.withTimeStamp(beat * 480.0); };
    juce::MidiMessageSequence meta, notes;
    meta.addEvent(message(juce::MidiMessage::tempoMetaEvent(int(60e6 / 87.0)), 0.0));
    meta.addEvent(message(juce::MidiMessage::timeSignatureMetaEvent(3, 4), 0.0));
    const auto add = [&](int channel, int note, double beat, double length) {
        notes.addEvent(message(juce::MidiMessage::noteOn(channel, note, juce::uint8(127)), beat));
        notes.addEvent(message(juce::MidiMessage::noteOff(channel, note), beat + length));
    };
    add(10, 36, 0.0, 0.1);
    add(1, 60, 0.5, 1.0);
    notes.addEvent(message(juce::MidiMessage::controllerEvent(10, 4, 0), 1.0));
    add(10, 38, 1.5, 0.1);
    add(10, 42, 5.75, 0.6);
    notes.sort();
    juce::MidiFile file;
    file.setTicksPerQuarterNote(480);
    file.addTrack(meta);
    file.addTrack(notes);
    juce::MemoryOutputStream written;
    file.writeTo(written);

    juce::String error;
    juce::MemoryInputStream stream(written.getData(), written.getDataSize(), false);
    const auto loop = ui::readMidiFileLoop(stream, error);
    bool ok = loop.has_value() && loop->events.size() == 4 && loop->lengthBeats == 6.0 && std::fabs(loop->bpm - 87.0) < 0.01;
    if (ok) {
        const auto& e = loop->events;
        ok = e[0].midiNote == 36 && e[0].beatOffset == 0.0 && e[0].velocity == 1.0f && e[1].isCc4 && e[1].velocity == 1.0f &&
             e[1].beatOffset == 1.0 && e[2].midiNote == 38 && e[2].beatOffset == 1.5 && e[3].midiNote == 42 &&
             e[3].beatOffset == 5.75;
    }
    check(ok, "a MIDI file's drum channel becomes a loop of whole bars, with its pedal and its tempo");

    const juce::File good = juce::File::createTempFile("mid"), bad = juce::File::createTempFile("mid");
    good.replaceWithData(written.getData(), written.getDataSize());
    bad.replaceWithText("not music");
    Played kit;
    Window window(kit.host.processor);
    StickworksEditor& editor = *window.editor;
    auto& transport = widget<ui::TransportBar>(editor, "transport");
    auto& pattern = widget<juce::ComboBox>(editor, "pattern");
    transport.loadMidiFile(bad);
    editor.refresh();
    ok = pattern.getSelectedId() == 1 && widget<juce::Label>(editor, "status_errors").getText().contains("isn't a MIDI file");
    kit.host.set(P::kLoopSwingId, 0.5f);
    transport.loadMidiFile(good);
    editor.refresh();
    ok = ok && pattern.getText() == "Custom: " + good.getFileNameWithoutExtension() && pattern.isItemEnabled(6) &&
         widget<juce::Label>(editor, "status_errors").getText().isEmpty() && kit.host.get(P::kLoopPatternId) == 5.0f &&
         std::fabs(kit.host.get(P::kLoopBpmId) - 87.0f) < 0.01f && kit.host.get(P::kLoopSwingId) == 0.0f &&
         kit.host.get(P::kLoopPlayingId) == 0.0f;
    press(widget<juce::Button>(editor, "play"));
    ok = ok && kit.next() == strikeOn(kKick, Articulation::Default, 1.0);
    good.deleteFile();
    bad.deleteFile();
    check(ok, "loading one picks it, and it plays from its first beat; a file that isn't one changes nothing and says why");
}

// ---- Whole kits, and MIDI Learn ------------------------------------------------------------------------------------------------------------

void checkKitStrip()
{
    Host host;
    host.start({1, 2});
    P& processor = host.processor;
    Window window(processor);
    StickworksEditor& editor = *window.editor;
    auto& kits = widget<juce::ComboBox>(editor, "kits");
    auto& strip = widget<ui::KitFileStrip>(editor, "kit_files");
    auto& errors = widget<juce::Label>(editor, "status_errors");
    const auto presets = builtInKitPresets();
    bool ok = kits.getNumItems() == int(presets.size()) && kits.getSelectedId() == 0 && kits.getText() == "Pick a kit";
    const auto pick = [&](int item) {
        kits.setSelectedId(item);  // reported later, and the timer comes first
        editor.refresh();
        deliverMessages();
        editor.refresh();
    };
    for (std::size_t i = 0; i < presets.size(); ++i) {
        pick(int(i) + 1);
        ok = ok && kits.getText() == presets[i].name && processor.kitName() == presets[i].name &&
             processor.requestedModelId(kKick) == presets[i].slots[0].modelId && showsSpecs(editor, processor, editor.selectedSlot());
    }
    pick(2);
    const auto loaded = values(processor);
    type(widget<juce::Slider>(editor, "tune"), "7");
    editor.refresh();
    ok = ok && kits.getText() == juce::String(presets[1].name) + " (edited)" && values(processor) != loaded;
    pick(2);
    check(ok && kits.getText() == presets[1].name && values(processor) == loaded,
          "the kit box puts in the preset that is picked, says when it has been edited, and brings it back when it is picked "
          "again");

    const juce::File good = juce::File::createTempFile("drumkit"), bad = juce::File::createTempFile("drumkit");
    bad.replaceWithText("not a kit");
    strip.saveFile(good);
    editor.refresh();
    ok = kits.getText() == good.getFileName();
    pick(4);
    const auto other = values(processor);
    strip.loadFile(bad);
    editor.refresh();
    ok = ok && values(processor) == other && kits.getText() == presets[3].name &&
         errors.getText() == "Could not load " + bad.getFileName() + ": it isn't a kit file";
    strip.loadFile(good);
    editor.refresh();
    ok = ok && values(processor) == loaded && kits.getText() == good.getFileName() && errors.getText().isEmpty();
    good.deleteFile();
    bad.deleteFile();
    check(ok, "a kit is saved to a file and loaded again from the window, and a file that isn't one changes nothing and says "
              "why");
}

void checkLearnButton()
{
    Host host;
    host.start({1, 2});
    P& processor = host.processor;
    Stereo out;
    const auto play = [&](int note) {
        juce::MidiBuffer midi;
        midi.addEvent(juce::MidiMessage::noteOn(10, note, juce::uint8(100)), 0);
        host.run(midi, out);
    };
    {
        Window window(processor);
        StickworksEditor& editor = *window.editor;
        auto& learn = widget<juce::TextButton>(editor, "learn");
        auto& note = widget<juce::Label>(editor, "midi_note");
        auto& errors = widget<juce::Label>(editor, "status_errors");
        editor.selectSlot(kCrash);
        editor.refresh();
        bool ok = note.getText() == "MIDI note 49" && !learn.getToggleState();
        learn.onClick();
        editor.refresh();
        ok = ok && note.getText() == "Play a note..." && learn.getToggleState() && processor.midiLearnSlot() == kCrash;
        play(36);
        editor.refresh();
        ok = ok && note.getText() == "MIDI note 36" && !learn.getToggleState() && processor.midiNoteSlot(36) == kCrash &&
             errors.getText() == "MIDI note 36 now plays " + ui::slotTitle(kCrash) + ", not " + ui::slotTitle(kKick);
        editor.selectSlot(kKick);
        editor.refresh();
        ok = ok && note.getText() == "Note 36 taken" && errors.getText().isEmpty();
        check(ok, "Learn gives the selected slot the next note that is played, and says which slot has lost it");

        learn.onClick();
        learn.onClick();
        ok = processor.midiLearnSlot() == -1 && !learn.getToggleState();
        learn.onClick();
        editor.selectSlot(kSnare);
        editor.refresh();
        ok = ok && processor.midiLearnSlot() == -1 && note.getText() == "MIDI note 38";
        learn.onClick();
        check(ok && processor.midiLearnSlot() == kSnare, "Learn is called off by pressing it again and by selecting another "
                                                         "slot");
    }
    play(70);
    processor.applyLearnedNote();
    check(processor.midiLearnSlot() == -1 && processor.slotMidiNote(kSnare) == 38, "and by closing the window");
}

void checkPlugInWindow()
{
    juce::AudioProcessor::setTypeOfNextNewPlugin(juce::AudioProcessor::wrapperType_AudioUnit);
    Host host;
    juce::AudioProcessor::setTypeOfNextNewPlugin(juce::AudioProcessor::wrapperType_Undefined);
    host.start({1, 2});
    Window window(host.processor);
    auto& dispatch = widget<juce::ComboBox>(*window.editor, "dispatch");
    window.editor->refresh();
    check(!dispatch.isEnabled() && dispatch.getSelectedId() == 1, "a plug-in's window shows Step 1, and offers no other");
}

// ---- Layout ----------------------------------------------------------------------------------------------------------------------------

struct LayoutFaults {
    juce::StringArray list;
    void add(const juce::Component& c, const juce::String& what)
    {
        juce::String path;
        for (const juce::Component* p = &c; p != nullptr; p = p->getParentComponent())
            path = (p->getComponentID().isNotEmpty() ? p->getComponentID() : p->getName()) + "/" + path;
        list.addIfNotAlreadyThere(path + " " + c.getBounds().toString() + ": " + what);
    }
};

void needsWidth(LayoutFaults& faults, const juce::Component& c, const juce::Font& font, const juce::String& text, float width,
                float height)
{
    if (const float needed = juce::GlyphArrangement::getStringWidth(font, text); needed > width + 0.01f)
        faults.add(c, "'" + text + "' needs " + juce::String(needed, 1) + " of " + juce::String(width, 1));
    if (text.isNotEmpty() && font.getHeight() > height + 1.0f)
        faults.add(c, "'" + text + "' is " + juce::String(font.getHeight(), 1) + " high, in " + juce::String(height, 1));
}

// Every visible child inside its parent, no two siblings overlapping, and every text at its full size.
void inspectLayout(juce::Component& parent, LayoutFaults& faults)
{
    const auto& children = parent.getChildren();
    for (int i = 0; i < children.size(); ++i) {
        juce::Component& child = *children[i];
        if (!child.isVisible())
            continue;
        const auto bounds = child.getBounds();
        if (bounds.isEmpty() || !parent.getLocalBounds().contains(bounds))
            faults.add(child, bounds.isEmpty() ? "is empty" : "sticks out of its parent");
        for (int j = i + 1; j < children.size(); ++j)
            if (children[j]->isVisible() && bounds.intersects(children[j]->getBounds()))
                faults.add(child, "overlaps " + children[j]->getComponentID() + children[j]->getName());

        auto& look = child.getLookAndFeel();
        if (auto* label = dynamic_cast<juce::Label*>(&child)) {
            const auto area = label->getBorderSize().subtractedFrom(label->getLocalBounds());
            needsWidth(faults, child, label->getFont(), label->getText(), float(area.getWidth()), float(area.getHeight()));
        } else if (auto* toggle = dynamic_cast<juce::ToggleButton*>(&child)) {
            const auto area = ui::KitLookAndFeel::textArea(*toggle);
            needsWidth(faults, child, ui::KitLookAndFeel::toggleFont(), toggle->getButtonText(), float(area.getWidth()),
                       float(area.getHeight()));
        } else if (auto* button = dynamic_cast<juce::TextButton*>(&child)) {
            const auto area = ui::KitLookAndFeel::textArea(*button);
            needsWidth(faults, child, look.getTextButtonFont(*button, button->getHeight()), button->getButtonText(),
                       float(area.getWidth()), float(area.getHeight()));
        }
        if (dynamic_cast<juce::Viewport*>(&child) == nullptr)
            inspectLayout(child, faults);
    }
}

void report(const LayoutFaults& faults)
{
    for (int i = 0; i < std::min(25, faults.list.size()); ++i)
        std::printf("       %s\n", faults.list[i].toRawUTF8());
}

void checkLayout()
{
    const std::pair<int, int> sizes[] = {{960, 600}, {960, 1000}, {1080, 640}, {1237, 733}, {1600, 600}, {1600, 1000}};
    Host host;
    host.start({2, 4});
    host.blockSize = 2048;  // the longest times
    host.sampleRate = 44100.0;
    host.start({2, 4});
    Window window(host.processor);
    StickworksEditor& editor = *window.editor;
    LayoutFaults faults;
    int layouts = 0;
    const auto inspect = [&] {
        for (const auto& [width, height] : sizes) {
            editor.setSize(width, height);
            editor.refresh();
            inspectLayout(editor, faults);
            ++layouts;
        }
    };

    // The default kit; every Model in the selected slot; every slot with the Model whose name is the longest; and none.
    for (int s = 0; s < drum::kTotalKitSlots; ++s) {
        editor.selectSlot(s);
        inspect();
    }
    std::size_t longest = 0;
    const auto models = drum::ModelRegistry::list();
    for (std::size_t m = 0; m < models.size(); ++m) {
        if (ui::shortModelName(models[m]).length() > ui::shortModelName(models[longest]).length())
            longest = m;
        for (const int s : {kSnare, kCrash + 9}) {
            host.processor.selectModel(s, models[m].id);
            editor.selectSlot(s);
            const auto specs = host.processor.activeParamSpecs(s);
            for (const float norm : {-1.0f, 0.0f, 1.0f}) {
                for (std::size_t i = 0; i < specs.size() && norm >= 0.0f; ++i)
                    parameter(host.processor, P::slotModId(s, int(i))).setValueNotifyingHost(norm);
                inspect();
            }
        }
    }
    for (int s = 0; s < drum::kTotalKitSlots; ++s)
        host.processor.selectModel(s, models[longest].id);
    inspect();
    for (const float norm : {0.0f, 1.0f}) {  // the other sliders' ends
        for (auto* p : host.processor.getParameters())
            if (static_cast<juce::AudioProcessorParameterWithID*>(p)->paramID != P::kLoopPlayingId)
                p->setValueNotifyingHost(norm);
        inspect();
    }
    Stereo out;
    host.processor.setHatPedal(0.55f);
    host.set(P::kLoopPlayingId, 1.0f);
    host.run(1, out);
    host.set(P::kLoopPlayingId, 0.0f);
    host.run(1, out);
    inspect();
    // An error, and counters after a bad night.
    host.processor.selectModel(kCrash + 9, "a_model_with_quite_a_long_id");
    editor.refresh();
    widget<juce::Label>(editor, "status_counters")
        .setText("NaN/Inf fixed: 1234567    Limited: 1234567890    Callback overruns: 12345    Late blocks: 123456    "
                 "Size mismatches: 12345    Dropped events: 123456, requests: 12345",
                 juce::dontSendNotification);
    widget<juce::Label>(editor, "status_device")
        .setText("192000 Hz    2048-sample blocks    Step 2: 4 blocks, 185.8 ms added (worker not in the device's workgroup)",
                 juce::dontSendNotification);
    for (const auto& [width, height] : sizes) {
        editor.setSize(width, height);
        inspectLayout(editor, faults);
        ++layouts;
    }
    // Every kit, edited, while the crash learns a note and after it has taken the ride's.
    for (int i = 0; i < int(builtInKitPresets().size()); ++i) {
        host.processor.loadKitPreset(i);
        editor.selectSlot(kRide);
        inspect();
        host.set(P::slotParamId(kKick, "tune"), 5.0f);
        host.processor.startMidiLearn(kRide);
        inspect();
        host.processor.setSlotMidiNote(kCrash, 51);
        host.processor.cancelMidiLearn();
        inspect();
        host.processor.setSlotMidiNote(kCrash, -1);
    }
    for (int s = 0; s < drum::kTotalKitSlots; ++s)
        host.processor.selectModel(s, "none");
    inspect();
    report(faults);
    check(faults.list.isEmpty(), "in " + std::to_string(layouts) + " layouts from 960x600 to 1600x1000, with every Model, "
                                 "nothing overlaps, sticks out or is cut short");

    // Every value that a slider can show, in its own box, at the size where the boxes are the narrowest.
    editor.setSize(StickworksEditor::kMinWidth, StickworksEditor::kMinHeight);
    LayoutFaults texts;
    int swept = 0;
    float narrowest = 1000.0f;
    const auto sweep = [&](const juce::String& id, const auto& textAt) {
        auto& slider = widget<juce::Slider>(editor, id);
        const juce::Label& box = textBox(slider);
        const float room = float(box.getBorderSize().subtractedFrom(box.getLocalBounds()).getWidth());
        narrowest = std::min(narrowest, room);
        for (int i = 0; i <= 1000; ++i, ++swept)
            needsWidth(texts, slider, box.getFont(), textAt(float(i) / 1000.0f), room, float(box.getHeight()));
    };
    for (const auto& info : models) {
        host.processor.selectModel(kSnare, info.id);
        editor.selectSlot(kSnare);
        editor.refresh();
        const auto specs = host.processor.activeParamSpecs(kSnare);
        for (std::size_t i = 0; i < specs.size(); ++i)
            if (specs[i].kind == ParamKind::Float)
                sweep(modId(int(i)), [&](float norm) { return ui::modifierText(specs[i], norm); });
    }
    for (const auto& [widgetId, paramId] : {std::pair<const char*, juce::String>{"gain", P::slotParamId(kSnare, "gain")},
                                            {"pan", P::slotParamId(kSnare, "pan")}, {"tune", P::slotParamId(kSnare, "tune")},
                                            {"decay", P::slotParamId(kSnare, "decay")}, {"masterGain", P::kMasterGainId},
                                            {"velocity", P::kVelocityId}, {"bpm", P::kLoopBpmId}})
        sweep(widgetId, [&, &id = paramId](float norm) { return parameter(host.processor, id).getText(norm, 0); });
    for (const char* id : {"swing", "pedal", "overhead", "room", "room_size", "bus_comp", "bleed"})
        sweep(id, [&](float norm) { return widget<juce::Slider>(editor, id).getTextFromValue(double(norm)); });
    report(texts);
    char text[160];
    std::snprintf(text, sizeof text, "every value of every slider fits its own box at 960x600 (%d values; the narrowest box "
                                     "has room for %.0f)", swept, double(narrowest));
    check(texts.list.isEmpty(), text);

    // A loop's name is the one text of any length: the box shows as much of it as fits, and its menu all of it.
    const auto beat = drum::LoopEvent{};
    host.processor.loadCustomLoop({&beat, 1}, 4.0, "A file whose name goes on for much longer than any menu is wide, take 27 (final)");
    host.processor.pickLoopPattern(5);
    editor.refresh();
    LayoutFaults named;
    inspectLayout(editor, named);
    const bool onlyTheName = named.list.size() == 1 && named.list[0].contains("/pattern/") && named.list[0].contains("needs");
    if (!onlyTheName)
        report(named);
    check(onlyTheName, "a custom loop's name that is too long is cut short in its own box, and moves nothing");
}

void checkBibliographyOverlay()
{
    const auto markdown = juce::String::fromUTF8(ui::kBibliographyMarkdown);
    bool ok = markdown.startsWith("# Bibliography") && markdown.contains("Bilbao") &&
              markdown.contains("Ducceschi") && markdown.containsIgnoreCase("waveguide");
    Host host;
    Window window(host.processor);
    auto& editor = *window.editor;
    const auto before = values(host.processor);
    WriteCounter writes(host.processor);
    ok = pickAppMenu(editor, ui::AppMenuAction::bibliography) && ok;
    auto* overlay = findById(editor, "bibliography_overlay");
    if (overlay == nullptr) {
        check(false, "the app menu opens the embedded Bibliography overlay");
        return;
    }
    auto& filter = widget<juce::TextEditor>(*overlay, "bibliography_search");
    auto& count = widget<juce::Label>(*overlay, "bibliography_count");
    auto& viewport = widget<juce::Viewport>(*overlay, "bibliography_viewport");
    auto& results = *viewport.getViewedComponent();
    const int sources = count.getText().getIntValue();
    bool doi = false, url = false;
    for (auto* citation : results.getChildren())
        for (auto* child : citation->getChildren())
            if (auto* link = dynamic_cast<juce::HyperlinkButton*>(child)) {
                const auto address = link->getURL().toString(true);
                doi = doi || address == "https://doi.org/10.1016/j.jsv.2015.01.029";
                url = url || address == "https://arxiv.org/abs/2206.12391";
            }
    ok = ok && overlay->isVisible() && sources > 20 && doi && url;
    filter.setText("BILBAO");
    deliverMessages();
    const int filtered = count.getText().getIntValue();
    ok = ok && filtered > 1 && filtered < sources && filtered == results.getNumChildComponents();
    filter.setText("no-matching-reference");
    deliverMessages();
    ok = ok && count.getText() == "0 sources" && results.getNumChildComponents() == 0;
    filter.setText("");
    deliverMessages();
    LayoutFaults faults;
    for (const auto& [width, height] : {std::pair{960, 600}, std::pair{1080, 640}, std::pair{1600, 1000}}) {
        editor.setSize(width, height);
        inspectLayout(*overlay, faults);
        inspectLayout(results, faults);
    }
    report(faults);
    ok = ok && faults.list.isEmpty() && count.getText().getIntValue() == sources;

    overlay->keyPressed(juce::KeyPress(juce::KeyPress::escapeKey));
    ok = ok && !overlay->isVisible();
    ok = pickAppMenu(editor, ui::AppMenuAction::shortcuts) && ok;
    if (auto* shortcuts = findById(editor, "information_overlay")) {
        ok = ok && shortcuts->getName() == "Keyboard & Mouse Shortcuts" && shortcuts->isVisible();
        pressAt(*shortcuts, {1.0f, 1.0f});
        ok = ok && !shortcuts->isVisible();
    } else {
        ok = false;
    }
    ok = pickAppMenu(editor, ui::AppMenuAction::about) && ok;
    if (auto* about = findById(editor, "information_overlay")) {
        ok = ok && about->getName() == "About Stickworks" && about->isVisible();
        widget<juce::TextButton>(*about, "overlay_close").triggerClick();
        deliverMessages();
        ok = ok && !about->isVisible();
    } else {
        ok = false;
    }
    check(ok && before == values(host.processor) && writes.writes == 0,
          "the app menu opens searchable embedded references with DOI and URL links, Shortcuts, and About");
}

void checkHeaderExtras()
{
    Host host;
    host.start({1, 2});
    auto& processor = host.processor;
    Window window(processor);
    auto& editor = *window.editor;
    auto& a = widget<juce::TextButton>(editor, "ab_a");
    auto& b = widget<juce::TextButton>(editor, "ab_b");
    auto& copy = widget<juce::TextButton>(editor, "ab_copy");
    const auto click = [&](juce::TextButton& button) {
        button.triggerClick();
        deliverMessages();
        editor.refresh();
    };
    host.set(P::slotParamId(kCrash, "tune"), 2.0f);
    const auto stateA = values(processor);
    WriteCounter writes(processor);
    bool ok = a.getToggleState() && !b.getToggleState() && writes.writes == 0;
    click(b);
    ok = ok && b.getToggleState() && values(processor) == stateA && writes.writes == 0;
    processor.selectModel(kCrash, "modal_cymbal_sav");
    host.set(P::slotParamId(kCrash, "tune"), -3.0f);
    host.set(P::kDryBypassId, 1.0f);
    const auto stateB = values(processor);
    click(a);
    ok = ok && a.getToggleState() && values(processor) == stateA && processor.requestedModelId(kCrash) == "modal_cymbal_cpu";
    click(b);
    ok = ok && values(processor) == stateB && processor.requestedModelId(kCrash) == "modal_cymbal_sav";
    const int beforeCopy = writes.writes;
    click(copy);
    ok = ok && copy.getToggleState() && writes.writes == beforeCopy;
    click(a);
    check(ok && values(processor) == stateB && processor.requestedModelId(kCrash) == "modal_cymbal_sav",
          "Kit A/B starts from the current kit, recalls different Models and settings, and copies the active kit");

    // A short kick with the dry bus leaves the output silent while the meters fall.
    host.set(P::kDryBypassId, 1.0f);
    Stereo out;
    host.run(1, out);
    const auto activity = processor.midiActivityCount();
    const bool zero = processor.masterPeakLeft() == 0.0f && processor.masterPeakRight() == 0.0f;
    juce::MidiBuffer midi;
    midi.addEvent(juce::MidiMessage::noteOn(10, 36, juce::uint8(127)), 0);
    midi.addEvent(juce::MidiMessage::controllerEvent(10, 7, 63), 3);
    midi.addEvent(juce::MidiMessage::noteOff(10, 36), 7);
    host.run(midi, out);
    const float left = processor.masterPeakLeft(), right = processor.masterPeakRight();
    const bool sawMidi = processor.midiActivityCount() == activity + 2;
    processor.selectModel(kKick, "none");
    host.run(20, out);
    const auto fallingLeft = processor.masterPeakLeft(), fallingRight = processor.masterPeakRight();
    host.run(int(3.0 * host.sampleRate / host.blockSize), out);
    editor.refresh();
    check(zero && left > 0.0f && right > 0.0f && fallingLeft > 0.0f && fallingRight > 0.0f &&
          fallingLeft < left && fallingRight < right && processor.masterPeakLeft() == 0.0f &&
          processor.masterPeakRight() == 0.0f && sawMidi,
          "the stereo meter rises on a Strike and falls to silence, while MIDI activity counts note-ons and CCs");
}

// ---- Painting --------------------------------------------------------------------------------------------------------------------------

// Stands where a cached image of the window would, and hears of every area that is to be painted again.
struct RepaintCounter final : juce::CachedComponentImage {
    void paint(juce::Graphics&) override {}
    bool invalidateAll() override
    {
        ++whole;
        return true;
    }
    bool invalidate(const juce::Rectangle<int>& area) override
    {
        areas.add(area);
        return true;
    }
    void releaseResources() override {}
    int whole = 0;
    juce::RectangleList<int> areas;
};

void checkRepaints()
{
    Host host;
    host.start({1, 2});
    Window window(host.processor);
    StickworksEditor& editor = *window.editor;
    Stereo out;
    host.run(20, out);
    editor.refresh();
    auto* repaints = new RepaintCounter;
    editor.setCachedComponentImage(repaints);  // which owns it, and paints once to begin with
    repaints->whole = 0;
    for (int i = 0; i < 100; ++i) {
        host.run(1, out);
        editor.refresh();
    }
    const bool quiet = repaints->whole == 0 && repaints->areas.isEmpty();

    host.processor.pushUiEvent(kCrash, {.type = ModelEventType::Strike, .velocity = 1.0f});
    for (int i = 0; i < 20; ++i) {
        host.run(1, out);
        editor.refresh();
    }
    const auto boundsOf = [&](const juce::String& id) {
        auto* c = findById(editor, id);
        return editor.getLocalArea(c->getParentComponent(), c->getBounds());
    };
    juce::RectangleList<int> allowed(boundsOf("pad_crash_1"));
    allowed.add(boundsOf(rowId(kCrash)).withWidth(4));
    allowed.add(boundsOf("master_meter"));
    allowed.add(boundsOf("status_counters"));  // the limiter may count
    juce::RectangleList<int> outside(repaints->areas);
    outside.subtract(allowed);
    if (!quiet || !outside.isEmpty())
        for (const auto& area : quiet ? outside : repaints->areas)
            std::printf("       painted%s: %s\n", quiet ? "" : " while quiet, or later", area.toString().toRawUTF8());
    check(quiet && repaints->whole == 0 && !repaints->areas.isEmpty() && outside.isEmpty(),
          "the timer paints nothing while idle, and a ringing Drum repaints its pad, slot meter and master meter");
    editor.setCachedComponentImage(nullptr);
}

} // namespace

void checkEditor()
{
    checkModifierText();
    checkEveryModel();
    checkNothingWritten();
    checkSwitching();
    checkLoadedState();
    checkPads();
    checkRightClickProperties();
    checkMenuLifetime();
    checkModelDiscovery();
    checkTransport();
    checkPedal();
    checkMixBusStrip();
    checkDispatchMenu();
    checkMidiFile();
    checkKitStrip();
    checkLearnButton();
    checkPlugInWindow();
    checkLayout();
    checkBibliographyOverlay();
    checkHeaderExtras();
    checkRepaints();
}

// ---- --snapshots -----------------------------------------------------------------------------------------------------------------------

bool writeSnapshots(const std::string& directory)
{
    const juce::File folder = juce::File::getCurrentWorkingDirectory().getChildFile(juce::String(directory));
    if (!folder.createDirectory())
        return false;
    Host host;
    host.start({2, 2});
    host.processor.selectModel(5, "modal_parametric");  // a sixth Shell slot, with a pad of its own
    Window window(host.processor);
    StickworksEditor& editor = *window.editor;
    Stereo out;
    // A bar of the loop, so that the meters show something.
    host.processor.pickLoopPattern(0);
    host.set(P::kLoopPlayingId, 1.0f);
    host.run(int(2.05 * host.sampleRate / host.blockSize), out);

    const struct {
        const char* name;
        int slot;
    } cases[] = {{"shell_snare", kSnare}, {"hihat", kHat}, {"cymbal_crash", kCrash}, {"empty", 6}, {"choice_parametric", 5}};
    const auto write = [&](const juce::String& name) {
        const juce::Image image = editor.createComponentSnapshot(editor.getLocalBounds(), true, 2.0f);
        const auto size = juce::String(editor.getWidth()) + "x" + juce::String(editor.getHeight());
        const juce::File file = folder.getChildFile("editor_" + size + "_" + name + ".png");
        file.deleteFile();
        juce::FileOutputStream stream(file);
        std::printf("%s\n", file.getFullPathName().toRawUTF8());
        return stream.openedOk() && juce::PNGImageFormat().writeImageToStream(image, stream);
    };
    bool ok = true;
    for (const auto& [width, height] : {std::pair{960, 600}, std::pair{1080, 640}, std::pair{1600, 1000}}) {
        editor.setSize(width, height);
        host.processor.selectModel(kCrash, "modal_cymbal_cpu");
        for (const auto& c : cases) {
            editor.selectSlot(c.slot);
            deliverMessages();
            editor.refresh();
            ok = write(c.name) && ok;
        }
        host.processor.selectModel(kCrash, "modal_cymbal_sav");
        editor.selectSlot(kCrash);
        editor.refresh();
        ok = write("bilbao_sav") && ok;

        if (pickAppMenu(editor, ui::AppMenuAction::bibliography)) {
            ok = write("bibliography") && ok;
            if (auto* overlay = findById(editor, "bibliography_overlay"))
                overlay->keyPressed(juce::KeyPress(juce::KeyPress::escapeKey));
        } else {
            ok = false;
        }
    }
    return ok;
}

} // namespace dispatch_test
