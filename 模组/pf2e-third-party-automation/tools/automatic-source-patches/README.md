# Automatic source patch maintenance

The Linux service checks one observation before starting Foundry. The check matches the relevant code and its helper bindings. Package versions and SHA-256 hashes identify the input and backup.

| Capability in the startup log | Source | Evidence needed by the world |
|---|---|---|
| `native-damage-iwr` | `Data/systems/pf2e/pf2e.mjs` | The original target, item and IWR result, plus the separate actor and shield amounts after hardness and before PF2e writes HP. |

The `pf2e-third-party-source-capabilities` log lists the state of the observation. `source-verified` means the file passed its source check. A browser must still load the same package and qualify its runtime API. A `manual` row names the file, reason and GM handoff. The per-file `pf2e-third-party-source-patches` entries also report changed hashes.

When damage observation is unavailable, use the original damage card and adjudicate affected prevention or post-IWR abilities from the actor and shield results.

Startup no longer reads or patches Patreon. A Patreon file patched by an earlier release keeps that patch until Patreon is updated or the original is restored from `Backups/pf2e-third-party-patches`; TPA no longer marks world-time advances for it or subscribes to its observers. TPA also no longer subscribes to historical shared-pool observers. Toolbelt is read only when an interrupted historical transaction explicitly names it.

## Startup and recovery

The managed service holds `flock -n -E 78 -F <dataPath>/Config/.pf2e-iwr-startup.lock` across maintenance and the original Foundry process. The launcher imports `tools/automatic-source-patches/startup.mjs` and calls `runStartup(parseArguments(process.argv.slice(2)))`. Keep the original Node and Foundry arguments, working directory, PM2 container, five saved environment fields and legacy `--config-sha` diagnostic when updating the launcher. The idle check also verifies the owning process and open installation files.

The service saves changed source bytes in `Backups/pf2e-third-party-patches`, checks candidate syntax, then rechecks the source, manifest and idle guard before replacing the file. The next idle start checks a pending transaction against its saved hashes. A fully installed transaction is finalized. A partial historical PF2e/Toolbelt pair is restored together and rebuilt with the current targets. Preserve the pending record and originals when a hash or required file is missing. Changes made later by another package or administrator require inspection.

Use the normal service entry after a package update, inspect the capability row and refresh the clients. The historical standalone tools and their pinned inputs are available in their original release for offline restoration.

## Verifying a public API replacement

Use an isolated copy of the installation with the same package bytes and a GM and player client. Record the proposed public callback's arguments, invocation order and terminal result alongside the original observation for each case.

- Apply damage with resistance, actor hardness and a raised shield. Compare actor HP, shield HP, target, item and native Undo. Check a prevention case and two simultaneous hits against the same actor. A pre-write prevention decision must arrive before the HP update.
- With the authorized PF2e fixture paths set, run the source checkout tests below. In the isolated installation, restart again and check the files are byte-identical. Exercise a missing Toolbelt and an interrupted old transaction separately. Check the capability and its handoff in the startup log each time.

```sh
node --test tests/automatic-source-maintenance.test.mjs tests/automatic-source-startup.test.mjs tests/native-group-real-shapes.test.mjs tests/automatic-native-source-patches-870.test.mjs
```

A public hook can replace the observation once it supplies those results at the required point.
