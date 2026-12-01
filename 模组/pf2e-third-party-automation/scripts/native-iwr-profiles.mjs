export const NATIVE_IWR_BRIDGE_PROTOCOL='pf2e-third-party-automation:iwr:2';

// A bridge descriptor names the audited applyDamage shape it was built under.
// The method is compared with NATIVE_DAMAGE_REFERENCE (native-source-shapes.mjs)
// by rename-equivalence; upstream bundle hashes and versions are recorded as
// evidence only. Earlier releases wrote one id per release's bytes of that same
// shape, and the files they installed still qualify by shape.
export const NATIVE_DAMAGE_CONTRACT='pf2e-apply-damage:shape:1';
const EARLIER_DAMAGE_CONTRACTS=['pf2e-apply-damage:D:2','pf2e-apply-damage:O:2','pf2e-apply-damage:O:1','pf2e-apply-damage:D:1'];
export const isNativeDamageContract=id=>id===NATIVE_DAMAGE_CONTRACT||EARLIER_DAMAGE_CONTRACTS.includes(id);
