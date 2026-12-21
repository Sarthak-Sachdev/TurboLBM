#pragma once

#include <filesystem>
#include <map>
#include <memory>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "model/modules/manifest.hpp"

namespace turbolbm::model {

class ModuleRegistry {
public:
    void load_tree(const std::filesystem::path& root);
    void add(Module m);
    const Module* find(std::string_view name) const;
    std::vector<std::string> names() const;

private:
    std::map<std::string, Module, std::less<>> modules_;
};

struct ActiveSet {
    std::vector<const Module*> modules;
    std::set<std::string> capabilities;
    std::shared_ptr<std::vector<std::unique_ptr<Module>>> synthesised = std::make_shared<std::vector<std::unique_ptr<Module>>>();
    bool provides(std::string_view capability) const;
    std::vector<const FragmentDecl*> fragments(Stage) const;
};

bool pass_selected(const ActiveSet&, const PassDecl&);

bool writes_prescribed(const ActiveSet&, const std::string& set);

ActiveSet resolve(const ModuleRegistry&, std::span<const std::string> enabled);

struct ModelConfig;
ActiveSet resolve(const ModuleRegistry&, const ModelConfig&);
bool spreading_fast(const ActiveSet&, const ModelConfig&);

double resolved_reference(const SetDecl&, const Module& owner, const ModelConfig&);

}
