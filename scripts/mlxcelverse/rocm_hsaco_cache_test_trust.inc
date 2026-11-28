// Copyright 2026 Lablup Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// The POSIX trust rules of lablup/mlxcel#3527 for rocm_hsaco_cache_test.cpp:
// Rule 1 (a group-writable component of the trusted group) and Rule 2 (the
// descent below MLXCEL_CACHE_TRUSTED_ROOT, with entries through the pinned
// descriptor). Included after rocm_hsaco_cache_test_posix.inc, whose helpers it
// uses. Created directories may carry a setgid bit inherited from the base, so
// mode checks look at the permission bits only.

unsigned perm_of(const fs::path& path) {
  return mode_of(path) & 0777;
}

gid_t gid_of(const fs::path& path) {
  struct stat st;
  return ::lstat(path.c_str(), &st) == 0 ? st.st_gid : 0;
}

HsacoCacheTrust with_gid(std::int64_t gid) {
  HsacoCacheTrust trust;
  trust.trusted_gid = gid;
  return trust;
}

HsacoCacheTrust with_root(
    const fs::path& root,
    HsacoTrustedParent* parent = nullptr) {
  HsacoCacheTrust trust;
  trust.trusted_root = root;
  trust.parent = parent;
  return trust;
}

std::string read_entry(const fs::path& dir) {
  std::string hsaco;
  std::vector<std::pair<std::string, std::string>> kernels;
  return read_cached_hsaco(dir, kModule, hsaco, kernels, nullptr) ? hsaco
                                                                  : "";
}

// The one-component rule, on owners and modes no test host has.
void test_rule1_component() {
  const std::uint32_t me = kMe;
  const std::uint32_t mine = 1000;
  const auto refused = [&](std::uint32_t mode, std::uint32_t uid,
                           std::uint32_t gid, std::int64_t trusted) {
    const char* refusal = cache_component_refusal(
        {false, true, uid, 040000 | mode, gid}, me, false, trusted);
    return refusal == nullptr ? std::string() : std::string(refusal);
  };
  const std::string owner = "is not owned by the current user";
  const std::string shared = "is group- or other-writable";
  const std::int64_t none = kNoHsacoCacheTrustedGroup;

  check(refused(0770, me, mine, none) == shared, "rule 1: no trusted group");
  check(refused(0770, me, mine, mine).empty(), "rule 1: the trusted group");
  check(refused(0770, me, 2000, mine) == shared, "rule 1: another group");
  check(refused(0777, me, mine, mine) == shared, "rule 1: other write never");
  check(refused(0772, me, mine, mine) == shared, "rule 1: other write alone");
  check(refused(0770, 2000, mine, mine) == owner, "rule 1: another owner");
  check(refused(02775, 0, mine, mine).empty(), "rule 1: fsGroup volume root");
  check(refused(02775, 0, mine, none) == shared, "rule 1: fsGroup, no group");
  check(refused(02775, 0, 2000, mine) == shared, "rule 1: another volume group");
  check(refused(0770, me, 0, 0).empty(), "rule 1: gid 0 can be trusted");
  check(refused(0770, me, 0, none) == shared, "rule 1: -1 never matches");
  check(refused(01777, 0, mine, none).empty(), "rule 1: /tmp is unchanged");
}

// Rule 1 through the real walk and the components mlxcel creates.
void test_rule1_walk(const fs::path& base) {
  const auto euid = cache_current_euid();
  const std::string source = "src";

  // An explicit directory under a group-writable parent (a volume root with
  // fsGroup, or ~/.cache under user private groups).
  const auto shared = private_dir(base / "rule1-shared", 0770);
  const std::int64_t gid = gid_of(shared);
  const auto over = private_dir(shared / "over");
  const auto leaf = private_dir(over / kArch);
  plant_entry(leaf, source);
  ::chmod(leaf.c_str(), 0700);
  auto got = resolve_hsaco_cache_dir({over, {}, {}}, kVersion, kArch, euid);
  check(got.dir.empty(), "rule 1: refused without a trusted group");
  check(mentions(got, "group- or other-writable"), "rule 1: " + got.refusal);
  got = resolve_hsaco_cache_dir(
      {over, {}, {}}, kVersion, kArch, euid, with_gid(gid + 1));
  check(got.dir.empty(), "rule 1: refused for another gid");
  got = resolve_hsaco_cache_dir(
      {over, {}, {}}, kVersion, kArch, euid, with_gid(gid));
  check(!got.dir.empty(), "rule 1: the trusted group passes: " + got.refusal);
  check(blob_loaded(got.dir, &source), "rule 1: its entry loads");
  check(perm_of(shared) == 0770, "rule 1: the parent is not changed");

  // The leaf mlxcel creates may be group-writable too, under the same group.
  ::chmod(leaf.c_str(), 0770);
  got = resolve_hsaco_cache_dir(
      {over, {}, {}}, kVersion, kArch, euid, with_gid(gid));
  check(!got.dir.empty(), "rule 1: a group-writable <arch>: " + got.refusal);
  check(perm_of(leaf) == 0770, "rule 1: an explicit <arch> is not repaired");
  ::chmod(leaf.c_str(), 0700);

  // Other write is never excused.
  const auto open = private_dir(base / "rule1-open", 0777);
  const auto under_open = private_dir(open / "over");
  got = resolve_hsaco_cache_dir(
      {under_open, {}, {}}, kVersion, kArch, euid, with_gid(gid_of(open)));
  check(got.dir.empty(), "rule 1: other write is refused");
  check(!fs::exists(under_open / kArch), "rule 1: nothing created");

  // The home default under a group-writable ~/.cache.
  const auto home = private_dir(base / "rule1-home");
  const auto dot_cache = private_dir(home / ".cache", 0775);
  got = resolve_hsaco_cache_dir(
      {{}, {}, home}, kVersion, kArch, euid, with_gid(gid_of(dot_cache)));
  check(!got.dir.empty(), "rule 1: group-writable ~/.cache: " + got.refusal);
  check(perm_of(dot_cache) == 0775, "rule 1: ~/.cache is not changed");
  ::chmod(shared.c_str(), 0700);
  ::chmod(open.c_str(), 0700);
}

// MLXCEL_CACHE_TRUSTED_ROOT validation and the split of the cache path.
void test_trusted_root_value(const fs::path& base) {
  const auto resolve = [](const fs::path& value, const fs::path& cache,
                          HsacoTrustedRoot& out) {
    std::string ignored;
    const bool ok = resolve_hsaco_trusted_root(value, cache, out, ignored);
    check(ok == ignored.empty() || value.empty(), "root: reason iff ignored");
    return ignored;
  };
  const auto open = private_dir(base / "root-open", 0777);
  const auto other = private_dir(base / "root-other");
  const auto cache = open / "mlxcel" / "hsaco";
  HsacoTrustedRoot out;

  check(resolve({}, cache, out).empty() && out.root.empty(), "root: unset");
  check(
      resolve("rel/root", cache, out) ==
          "must be an absolute path, got \"rel/root\"",
      "root: relative");
  const auto missing = base / "root-missing";
  check(
      resolve(missing, cache, out)
              .rfind(missing.string() + " cannot be resolved (", 0) == 0,
      "root: missing");
  const auto file = base / "root-file";
  write_file(file, "");
  check(
      resolve(file, cache, out) == file.string() + " is not a directory",
      "root: a regular file");
  check(
      resolve(other, cache, out) ==
          other.string() + " is not an ancestor of " + cache.string(),
      "root: not an ancestor");
  check(
      resolve(open, open, out) ==
          open.string() + " is not an ancestor of " + open.string(),
      "root: the cache directory itself");
  check(out.root.empty(), "root: nothing set when ignored");
  check(resolve(open, cache, out).empty(), "root: a proper ancestor");
  check(
      out.root == open && out.below == fs::path("mlxcel") / "hsaco",
      "root: the split");
  check(
      resolve(open, open / "a" / ".." / "b", out).empty() && out.below == "b",
      "root: dot-dot is normalized");
  const auto alias = base / "root-alias";
  fs::create_directory_symlink(open, alias);
  check(
      resolve(alias, alias / "mlxcel", out).empty() && out.root == open &&
          out.below == "mlxcel",
      "root: spelled through a symlink above it");
  const auto deep = private_dir(open / "models");
  const auto door = base / "root-door";
  fs::create_directory_symlink(deep, door);
  check(
      resolve(open, door / "hsaco", out) ==
          open.string() + " is not an ancestor of " +
              (door / "hsaco").string(),
      "root: entered through a symlink from outside");
}

// The descent through resolve_hsaco_cache_dir, as jit_module.cpp calls it.
void test_trusted_root_descent(const fs::path& base) {
  const auto euid = cache_current_euid();
  const mode_t old_umask = ::umask(002);
  const std::string source = "src";
  const auto open = private_dir(base / "descent-open", 0777);
  const auto cache_root = open / "mlxcel";
  const HsacoCacheEnv env{{}, cache_root, {}};
  const auto expected = cache_root / "hsaco" / kVersion / kArch;

  // Control: the walk (main's rule) refuses the other-writable root.
  auto got = resolve_hsaco_cache_dir(env, kVersion, kArch, euid);
  check(got.dir.empty(), "descent control: the walk refuses");
  check(mentions(got, "group- or other-writable"), "control: " + got.refusal);
  check(!fs::exists(cache_root), "descent control: nothing created");

  got = resolve_hsaco_cache_dir(env, kVersion, kArch, euid, with_root(open));
  check(got.dir == expected, "descent: the cache path: " + got.refusal);
  check(got.ignored.empty(), "descent: the root is not ignored");
  for (auto p = expected; p != open; p = p.parent_path()) {
    check(perm_of(p) == 0700, "descent: created 0700: " + p.string());
  }
  check(perm_of(open) == 0777, "descent: the root is not changed");
  const std::vector<std::pair<std::string, std::string>> names = {{"k", "m"}};
  write_cached_hsaco(got.dir, kModule, "BLOB", names, source);
  check(perm_of(expected / (std::string(kModule) + ".hsaco")) == 0600, "0600");
  check(blob_loaded(got.dir, &source), "descent: a round trip");

  // An existing private chain is used as it is, by a second resolve.
  const auto again =
      resolve_hsaco_cache_dir(env, kVersion, kArch, euid, with_root(open));
  check(again.dir == expected, "descent: an existing chain: " + again.refusal);

  // The descriptor is the directory that was checked, wherever its path goes:
  // another directory of this user, shaped like the cache and holding a
  // planted entry, takes the first component's place.
  const auto shaped = private_dir(open / "shaped" / "hsaco" / kVersion / kArch);
  for (auto p = shaped; p != open; p = p.parent_path()) {
    ::chmod(p.c_str(), 0700);
  }
  plant_entry(shaped, source);
  check(
      ::rename(cache_root.c_str(), (open / "real").c_str()) == 0 &&
          ::rename((open / "shaped").c_str(), cache_root.c_str()) == 0,
      "descent: swap the first component");
  check(read_entry(got.dir) == "BLOB", "pinned: the checked entry is read");
  write_cached_hsaco(got.dir, kModule, "NEW", names, source);
  check(
      read_entry(open / "real" / "hsaco" / kVersion / kArch) == "NEW",
      "pinned: a publish lands in the checked directory");
  std::string planted;
  {
    std::ifstream file(
        cache_root / "hsaco" / kVersion / kArch / (std::string(kModule) + ".hsaco"),
        std::ios::binary);
    std::getline(file, planted);
  }
  check(planted == "PLANTED", "pinned: the swapped-in tree is not written");

  // A long module name nests below the pinned directory, through it.
  const std::string long_name(300, 'm');
  write_cached_hsaco(got.dir, long_name, "LONG", names, source);
  const auto nested = open / "real" / "hsaco" / kVersion / kArch /
      long_name.substr(0, 245);
  check(perm_of(nested) == 0700, "pinned: a nested directory, created 0700");
  check(
      !fs::exists(cache_root / "hsaco" / kVersion / kArch / long_name.substr(0, 245)),
      "pinned: nothing nested in the swapped-in tree");
  std::string hsaco;
  std::vector<std::pair<std::string, std::string>> kernels;
  check(
      read_cached_hsaco(got.dir, long_name, hsaco, kernels, &source) &&
          hsaco == "LONG",
      "pinned: the nested entry reads back");

  // The first component replaced by a symlink to an empty directory of this
  // user: a publish creates nothing there by path.
  const auto elsewhere = private_dir(base / "descent-elsewhere");
  check(
      ::rename(cache_root.c_str(), (open / "shaped-away").c_str()) == 0 &&
          ::symlink(elsewhere.c_str(), cache_root.c_str()) == 0,
      "descent: plant a symlink at the first component");
  write_cached_hsaco(got.dir, kModule, "AGAIN", names, source);
  check(fs::is_empty(elsewhere), "pinned: nothing created through the symlink");
  check(read_entry(got.dir) == "AGAIN", "pinned: published to the checked one");
  ::umask(old_umask);
}

// A second architecture is opened from the directory the first descent kept.
void test_trusted_root_second_arch(const fs::path& base) {
  const auto euid = cache_current_euid();
  const auto open = private_dir(base / "arch-open", 0777);
  const HsacoCacheEnv env{{}, open / "mlxcel", {}};
  HsacoTrustedParent parent;
  auto first = resolve_hsaco_cache_dir(
      env, kVersion, kArch, euid, with_root(open, &parent));
  check(!first.dir.empty(), "arch: the first: " + first.refusal);
  check(parent.fd >= 0, "arch: the parent is kept");
  check(
      parent.dir == open / "mlxcel" / "hsaco" / kVersion,
      "arch: the parent is the directory above <arch>");
  const auto shaped = private_dir(open / "shaped" / "hsaco" / kVersion);
  for (auto p = shaped; p != open; p = p.parent_path()) {
    ::chmod(p.c_str(), 0700);
  }
  check(
      ::rename((open / "mlxcel").c_str(), (open / "real").c_str()) == 0 &&
          ::rename((open / "shaped").c_str(), (open / "mlxcel").c_str()) == 0,
      "arch: swap the first component");
  const auto second = resolve_hsaco_cache_dir(
      env, kVersion, "gfx1201", euid, with_root(open, &parent));
  check(!second.dir.empty(), "arch: the second: " + second.refusal);
  check(
      fs::is_directory(open / "real" / "hsaco" / kVersion / "gfx1201") &&
          !fs::exists(open / "mlxcel" / "hsaco" / kVersion / "gfx1201"),
      "arch: created in the checked tree, not the swapped-in one");

  // A refused first descent is repeated for every later architecture.
  const auto refused_root = private_dir(base / "arch-refused", 0777);
  fs::create_directory_symlink(open / "real", refused_root / "mlxcel");
  HsacoTrustedParent refused;
  const HsacoCacheEnv refused_env{{}, refused_root / "mlxcel", {}};
  auto a = resolve_hsaco_cache_dir(
      refused_env, kVersion, kArch, euid, with_root(refused_root, &refused));
  check(a.dir.empty() && mentions(a, "is a symbolic link"), "arch: " + a.refusal);
  ::unlink((refused_root / "mlxcel").c_str());
  auto b = resolve_hsaco_cache_dir(
      refused_env, kVersion, "gfx1201", euid, with_root(refused_root, &refused));
  check(b.dir.empty() && b.refusal == a.refusal, "arch: the refusal repeats");
}

// MLX_HSACO_CACHE_DIR equal to the trusted root: <arch> is its first
// component, and the kept parent is the root's own descriptor.
void test_trusted_root_direct_parent(const fs::path& base) {
  const auto euid = cache_current_euid();
  const std::string source = "src";
  const auto open = private_dir(base / "direct-open", 0777);
  HsacoTrustedParent parent;
  const auto got = resolve_hsaco_cache_dir(
      {open, {}, {}}, kVersion, kArch, euid, with_root(open, &parent));
  check(got.dir == open / kArch, "direct: the cache path: " + got.refusal);
  check(parent.dir == open, "direct: the parent is the root itself");
  check(perm_of(open / kArch) == 0700, "direct: <arch> created 0700");
  const std::vector<std::pair<std::string, std::string>> names = {{"k", "m"}};
  write_cached_hsaco(got.dir, kModule, "BLOB", names, source);
  // Someone who can write the root swaps <arch> for a directory of this user
  // holding a planted entry.
  const auto shaped = private_dir(base / "direct-shaped");
  plant_entry(shaped, source);
  ::chmod(shaped.c_str(), 0700);
  check(
      ::rename((open / kArch).c_str(), (open / "real").c_str()) == 0 &&
          ::rename(shaped.c_str(), (open / kArch).c_str()) == 0,
      "direct: swap <arch>");
  check(read_entry(got.dir) == "BLOB", "direct: the checked entry is read");
  write_cached_hsaco(got.dir, kModule, "NEW", names, source);
  check(read_entry(open / "real") == "NEW", "direct: published to the checked one");
  std::string planted;
  {
    std::ifstream file(
        open / kArch / (std::string(kModule) + ".hsaco"), std::ios::binary);
    std::getline(file, planted);
  }
  check(planted == "PLANTED", "direct: the swapped-in directory is not written");
  // A second architecture opens from the root's kept descriptor.
  const auto second = resolve_hsaco_cache_dir(
      {open, {}, {}}, kVersion, "gfx1201", euid, with_root(open, &parent));
  check(second.dir == open / "gfx1201", "direct: a second arch: " + second.refusal);
}

// What someone who can write the root can put at the first component, and
// what the descent refuses below the root.
void test_trusted_root_refusals(const fs::path& base) {
  const auto euid = cache_current_euid();
  const std::string source = "src";
  const auto open = private_dir(base / "refuse-open", 0777);

  // A symlink planted at the first component below the root, to another
  // directory of this user shaped like the cache: refused, not resolved away.
  const auto shaped = private_dir(base / "refuse-shaped" / "hsaco" / kVersion / kArch);
  for (auto p = shaped; p != base; p = p.parent_path()) {
    ::chmod(p.c_str(), 0700);
  }
  plant_entry(shaped, source);
  fs::create_directory_symlink(base / "refuse-shaped", open / "mlxcel");
  HsacoTrustedRoot split;
  std::string ignored;
  check(
      resolve_hsaco_trusted_root(
          open, open / "mlxcel" / "hsaco" / kVersion / kArch, split, ignored) &&
          split.below == fs::path("mlxcel") / "hsaco" / kVersion / kArch,
      "planted: the split keeps the name as given");
  auto got = resolve_hsaco_cache_dir(
      {{}, open / "mlxcel", {}}, kVersion, kArch, euid, with_root(open));
  check(got.dir.empty(), "planted: refused");
  check(
      got.refusal == (open / "mlxcel").string() + " is a symbolic link",
      "planted: the symlink is named: " + got.refusal);
  check(!blob_loaded(got.dir, &source), "planted: nothing is loaded");

  // A symlink back to the root, and a dangling one, are refused too.
  fs::create_directory_symlink(open, open / "back");
  got = resolve_hsaco_cache_dir(
      {open / "back" / "x", {}, {}}, kVersion, kArch, euid, with_root(open));
  check(mentions(got, "is a symbolic link"), "back link: " + got.refusal);
  fs::create_directory_symlink(open / "nowhere", open / "dangling");
  got = resolve_hsaco_cache_dir(
      {open / "dangling", {}, {}}, kVersion, kArch, euid, with_root(open));
  check(mentions(got, "is a symbolic link"), "dangling: " + got.refusal);
  check(!fs::exists(open / "nowhere"), "dangling: nothing created through it");

  // Below the root the rule is stricter than the walk's: no group write,
  // whatever the group, and no other owner.
  const auto group = private_dir(open / "group", 0770);
  got = resolve_hsaco_cache_dir(
      {group, {}, {}}, kVersion, kArch, euid, [&] {
        auto trust = with_root(open);
        trust.trusted_gid = gid_of(group);
        return trust;
      }());
  check(
      got.refusal == group.string() + " is group- or other-writable",
      "descent: a group-writable component: " + got.refusal);
  check(perm_of(group) == 0770, "descent: an existing component is not chmodded");
  const auto mine = private_dir(open / "mine");
  got = resolve_hsaco_cache_dir(
      {mine, {}, {}}, kVersion, kArch, euid + 1, with_root(open));
  check(
      got.refusal == mine.string() + " is not owned by the current user",
      "descent: a component of another user: " + got.refusal);
  write_file(open / "file", "");
  got = resolve_hsaco_cache_dir(
      {open / "file", {}, {}}, kVersion, kArch, euid, with_root(open));
  check(
      got.refusal == (open / "file").string() + " is not a directory",
      "descent: a regular file: " + got.refusal);
  if (euid != 0 && fs::is_directory("/usr/share")) {
    // Root does not count as an owner below the trusted root.
    got = resolve_hsaco_cache_dir(
        {"/usr/share", {}, {}}, kVersion, kArch, euid, with_root("/usr"));
    check(
        got.refusal == "/usr/share is not owned by the current user",
        "descent: a root-owned component: " + got.refusal);
    check(!fs::exists(fs::path("/usr/share") / kArch), "descent: nothing made");
  }

  // An unusable value is ignored with its reason and the walk applies.
  got = resolve_hsaco_cache_dir(
      {open / "walked", {}, {}}, kVersion, kArch, euid, with_root("rel"));
  check(
      got.ignored == "must be an absolute path, got \"rel\"",
      "ignored: the reason: " + got.ignored);
  check(mentions(got, "group- or other-writable"), "ignored: the walk refuses");
  const auto priv = private_dir(base / "refuse-private");
  got = resolve_hsaco_cache_dir(
      {priv, {}, {}}, kVersion, kArch, euid, with_root(open));
  check(!got.ignored.empty(), "ignored: not an ancestor");
  check(got.dir == priv / kArch, "ignored: the walk accepts a private dir");
  ::chmod(group.c_str(), 0700);
}

void test_entry_refs() {
  const fs::path dir = "/cache/hsaco/v/gfx1151";
  const std::vector<HsacoPinnedDir> pinned = {{dir.string() + "/", 7}};
  const auto direct = hsaco_cache_entry_ref(pinned, dir / "mod.hsaco");
  check(direct.dir_fd == 7 && direct.name == "mod.hsaco", "ref: an entry");
  const auto nested = hsaco_cache_entry_ref(pinned, dir / "long" / "t.hsaco");
  check(nested.dir_fd == 7 && nested.name == "long/t.hsaco", "ref: nested");
  const auto sibling =
      hsaco_cache_entry_ref(pinned, "/cache/hsaco/v/gfx1151x/mod.hsaco");
  check(sibling.dir_fd == AT_FDCWD, "ref: a sibling that extends the name");
  check(
      hsaco_cache_entry_ref(pinned, dir).dir_fd == AT_FDCWD,
      "ref: the pinned directory itself goes by path");
  check(
      hsaco_cache_entry_ref({}, dir / "mod.hsaco").dir_fd == AT_FDCWD,
      "ref: nothing pinned");
}

void test_trust(const fs::path& base) {
  test_rule1_component();
  test_rule1_walk(base);
  test_trusted_root_value(base);
  test_trusted_root_descent(base);
  test_trusted_root_second_arch(base);
  test_trusted_root_direct_parent(base);
  test_trusted_root_refusals(base);
  test_entry_refs();
}
