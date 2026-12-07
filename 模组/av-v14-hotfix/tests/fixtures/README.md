# Standalone regression fixtures

The Chat tests load the module's actual `scripts/patches/chat.mjs`. Their fixtures contain only the needed original source excerpts, not the full Foundry bundle. No `output` directory, installed Foundry instance, network, or npm dependencies are needed to run them.

From the module directory, using the verified Node 26.7.0 runtime:

```sh
node --test tests/chat-coalescing.test.mjs
```

Expected: 21 passing tests. The optional `BASELINE` environment variable selects the original behavior for a deliberate regression control (the one test of the module's own installer is skipped under it); leave it unset for the actual patch tests.

- `chat-semaphore.js` / `chat-methods.json`: Semaphore and the three native ChatLog methods used by the tests.
- Each `*-provenance.json` records original source SHA-256, source locations, extraction details, and fragment hashes. Source paths in metadata are historical provenance, not test dependencies.

Foundry method bodies remain unchanged; Chat uses exact original slices.

Fixtures are committed/generated once. Regeneration alone requires the separately supplied original source files:

```sh
node scripts/build-chat-test-fixtures.mjs /path/to/foundry.mjs
```

The generators write only the named test fixtures. They do not modify the runtime patches, application data, or original source files.

## PF2e 8.6.0 and 8.6.1 source capture

`generate-item-name-8.6.0.js.txt`, `generate-item-name-8.6.1.js.txt` and `tokenizer-chat-native.json` preserve exact official PF2e function excerpts. The latter contains the complete 8.5.1, 8.6.0 and 8.6.1 `ChatMessagePF2e.renderHTML` methods. Provenance records release URLs, bundle and fragment SHA-256, and source offsets. Bundle hashes identify the source files. Since 0.6.28 no runtime guard hashes these two functions.

```sh
node scripts/build-pf2e-test-fixtures.mjs /8.5.1/pf2e.mjs /8.6.0/pf2e.mjs /8.6.1/pf2e.mjs
```

The generator verifies all three official bundle hashes before writing. Each render method is sliced up to its own closing brace, because 8.6.1 renames the private member that follows it. Naming regressions compare native outputs, generated names and map enumeration. Portrait tests execute the complete unmodified render methods with a small DOM fixture and isolated non-portrait listeners; they cover the registered wrapper, hidden/OOC messages, ordinary portraits and mirrored token scale. The 8.6.1 cases also assert that each function equals its 8.6.0 counterpart once the renamed compiler closures and private members are restored (plus, for item names, one `else` dropped after a returning branch). The installer regressions run the self-check against all three official functions and against altered copies whose early returns were removed. These checks do not replace browser rendering or third-party wrapper-order QA.

## DsN 6.4.6 source capture

`dsn-queue-6.4.6-native.json` and `dsn-chat-6.4.6-native.json` are exact excerpts from the released 6.4.6 `main.js`: the queue, Accumulator, DiceBox and ThrowEngine classes with the methods the queue recovery checks, and the seven ThrowPipeline methods of the chat contract (6.4.6 adds `_holdRoll`) with `RollRules`. The DiceBox and ThrowEngine classes are byte-identical to 6.4.5. The generator checks the bytes and SHA-256 of `main.js` and `module.json` before writing:

```sh
node scripts/build-dsn-646-test-fixture.mjs /path/to/modules/dice-so-nice
```

The chat, queue-completion and both bridge suites run each case on this profile as well; the chat suite adds held-roll cases for another user's roll on a client that hides dice.

## 0.6.23 source capture

`dsn-queue-6.4.3-native.json` is a separate fixture from the captured 6.4.3 installation. Its provenance records the bundle and manifest bytes and SHA-256, exact queue/Accumulator/DiceBox/ThrowEngine excerpts, and unchanged chat, model and quality fragment contracts. `dsn-queue-native.json` and the other historical fixtures retain their original 6.4.2 source pins.

The 6.4.3 generator verifies `source-capture.json`, `inventory.json` and the manifest before writing the new fixture. It checks every fragment first and writes only the new queue file:

```sh
node scripts/build-dsn-643-test-fixture.mjs /path/to/upstream
```

Both capture files must be alongside `upstream`. Queue completion and chat regressions exercise both source profiles, including asynchronous readiness, failures, late effects and replacement of batch owners during worker cleanup. These fixtures prove isolated behavior and source contracts; they do not measure live-world graphics or frame rate.

`persistent-bridge-0.5.4-native.json` independently preserves the captured PersistentDice adapter, including its actual ready, wrapper and dispose closures. Its generator checks the capture, inventory, manifest and adapter digest before writing this file:

```sh
node scripts/build-persistent-bridge-test-fixture.mjs /path/to/upstream
```

The bridge regressions execute this adapter against both native DsN profiles, in both installation orders, across recovery reinstall and native queue attach after a box rebuild. They preserve the bridge's actual function references and external completion observers. Ticker regressions cover every native animate identity consumer and run the installed Foundry Pixi ticker when `FVTT_NATIVE_APP` is available. The runtime keeps the native prototype function and its closures, with a stable owned instance wrapper for all native ticker registrations.

`dsn-worker-native.json` contains the exact worker RPC `exec` method, independently verified in both captured bundles. `persistent-bridge-settings-0.5.4-native.json` preserves the bridge's actual enable/disable factory, setting registration and constants from the same 0.5.4 capture. Their generators leave the existing queue and adapter fixtures unchanged:

```sh
node scripts/build-dsn-worker-test-fixture.mjs /current/upstream /legacy/upstream
node scripts/build-persistent-bridge-settings-test-fixture.mjs /current/upstream
```

Lifecycle regressions execute actual adapter ready/dispose during simulate, playback, effects, collision and position waits. The setting cases run the captured registered `enabled` onChange callback through the actual bridge factory and adapter, with controlled settings dispatch and small UI resource stubs. They cover successful and rejected batches, both installation orders, coherent off/on transitions and unknown ownership changes. They do not execute the whole module entry's synchronization or a rendered tray; those paths require browser QA.

## 0.6.22 source capture

The DsN chat, model and queue fixtures are exact excerpts from the remote installation's 6.4.2 `main.js`, verified against `source-capture.json`. Their required functions and completion consumers match 6.4.1. The DiceConfig `_prepareContext` excerpt was updated for 6.4.2's medium shadow choice and hidden-die filtering. The associated metadata records original bundle SHA-256, fragment offsets and fragment SHA-256; bundle hashes never authorize a runtime patch.

`bbmm-rules-native.json` includes only BBMM 1.4.11's two setting registrations and the native rule writer needed to prove the reader contract. `turn-lifecycle-native.json` records the current remote Reaction 1.4.3, Sustain 1.1.0 and Summons 2.20.2 callback provenance. Historical core and Toolbelt excerpts keep their original provenance.

The historical generator requires the original capture schema with a `versions` map. Do not use it to rewrite these source pins from a newer capture:

```sh
node scripts/build-current-test-fixtures.mjs /path/to/upstream
```

The capture's `source-capture.json` must be alongside `upstream`. Only the required function excerpts are published with the hotfix; third-party source bundles are not included.

## 0.6.2 additions

`patreon-3.2.28-refresh.json` contains only the three relation helpers, listener, outer callback and closed-array declaration needed for regression tests, with original full-bundle and prior source-patch digests. The full paid module bundle is not included. `hook-harness.mjs` shares the existing exact core Hooks fixture between Sundry, Patreon and broker lifecycle tests.

## 0.6.28 removals

The index adapter and the duration formatter cache were retired, and the timestamp repair no longer reads core source. Their fixtures (`babele-*.json`, `duration-core-14.367.json`, `timestamps-core-14.367.json`), the two Babele generators and their tests were removed with them. Earlier sections describe only fixtures that still exist.

Item names, the chat portrait, buffered audio stop, chat timestamps and the DsN quality locks no longer compare function text at runtime. The PF2e and DsN excerpts stay as test inputs: the regressions run the unmodified upstream functions, and additionally run altered copies to show that a changed function body still installs and that each runtime guard stands down when its precondition fails.

## 0.6.34 additions

`item-activations-14.3.3.json` holds pf2e-item-activations 14.3.3's `generate-activation.js` and `on-create.js` whole, the marker/activate/deactivate part of `activate.js`, the ready-time `TEXT` setup and `setModuleFlag` from `misc.js`, the `SPECIFIC_*` tables from `const.js`, the module's `code` and `traits` strings in `cn` and `en`, and the homebrew feat traits from its manifest. From the official PF2e 8.7.0 bundle it takes `sluggify` and `CONFIG.PF2E.actionTraits` (resolved from the bundle's object literals); labels come from PF2e's `en.json` and pf2_cn's `zh_Hans.json`. `samples` are activation paragraphs from world item descriptions, with the item's name and slug and nothing else from the item. Provenance records the SHA-256 of every source file.

```sh
node scripts/build-item-activations-test-fixture.mjs /pf2e-item-activations /8.7.0/pf2e.mjs /8.7.0/lang/en.json /pf2_cn/zh_Hans/zh_Hans.json samples.json
```

`pf2e-8.7.0-token-size.json` holds an exact slice of the official PF2e 8.7.0 bundle: `ActiveEffectPF2e.applyChange`. Provenance records the bundle SHA-256 and the slice's offsets and SHA-256.

```sh
node scripts/build-pf2e-870-token-test-fixture.mjs /8.7.0/pf2e.mjs
```

Both generators check the PF2e bundle digest before writing. The Item Activations regressions run the module's own generator and `augmentAction` in a VM, drop invalid traits and sort the rest as PF2e does before `preCreateItem`, and then run the hook. The TokenImage regressions run the unmodified `applyChange` over a recording parent class, and altered copies (the #23641 gate, renamed minified names, a changed branch).

`sound-stop.test.mjs` was removed with the buffered audio stop repair; it had no fixture of its own. `turn-lifecycle-native.json` keeps the Reaction 1.4.3 callback, which the tests now use to show that callback stays native.

The Summons Assistant callbacks in `summons-2.20.3-deleteItem.js.txt` and `summons-2.21.1-deleteItem.js.txt` use the same MIT license (https://github.com/ChasarooniZ/pf2e-summons-assistant).

The pf2e-item-activations sources in `item-activations-14.3.3.json` are copied under the module's MIT license (https://github.com/ChasarooniZ/pf2e-item-activations):

```text
MIT License

Copyright (c) 2020 Repository Owner

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## 0.6.35 changes

`calendaria-hud.json` still holds Calendaria 1.4.8's HUD class as the runtime reports it. Since 0.6.35 the runtime no longer fingerprints that class; it compares the shapes of `_onRender` and `_onClose` (`scripts/source-shape.mjs`). The regressions run the class unchanged, with two private members trading names and two module bindings renamed, and with three edits to the logic of those two methods.

Two more tests read the released bundles named by `CALENDARIA_148_BUNDLE` and `CALENDARIA_1410_BUNDLE` and check each file's SHA-256. Each takes the HUD class as the shortest slice from its declaration that compiles and evaluates it; only its static fields run, with the harness Application as base and an inert stand-in for every other free name. The installer runs on that class and on the same three edits. The tests are skipped when the variables are unset; the bundles are not part of this repository.

## 0.6.40 changes

The battle form repair was retired, and `battle-form-size.test.mjs` with it. The `ActorPF2e#applyActiveEffects`, `ActorSizePF2e` and size list slices it alone used were dropped from `pf2e-8.7.0-token-size.json` and its generator.

`stealthy-hide.json` holds exact slices of PF2e Stealthy's `dist/main.min.js` from the 1.6.1 and 1.5.0 release archives: from 1.6.1 the Hide resolver (`resolveHide` in `src/hide.js`, the one reading the undeclared `SLUGS`), the bundled `SLUGS` object and the `DOS`, `STEALTH` and `STEALTH_LABELS` constants the resolver uses; from 1.5.0 its Hide resolver. Provenance records each bundle's SHA-256 and each slice's offsets and SHA-256.

```sh
node scripts/build-stealthy-test-fixture.mjs /1.6.1/dist/main.min.js /1.5.0/dist/main.min.js
```

The generator checks both bundle digests before writing. The regressions run the 1.6.1 resolver in a VM, with a stand-in for the lookup of the hider's current stealth, before and after the patch installs on that VM's global. Two more tests read the whole bundles named by `STEALTHY_161_BUNDLE` and `STEALTHY_150_BUNDLE`, check each file's SHA-256 and that the fixture slices sit at their recorded offsets, and run the installer on the bundle as Stealthy's esmodule. They are skipped when the variables are unset; the bundles are not part of this repository.

The pf2e-stealthy sources in `stealthy-hide.json` are copied under the module's MIT license (https://github.com/Eligarf/pf2e-stealthy):

```text
MIT License

Copyright (c) 2024 Eligarf

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
