# Host runner build provenance

The release runner uses the unchanged ABI header and a single 139,264-byte guarded cache. Only the active 8-row runs participate in validation of the slot list. Sorted accepts a contiguous subrange of a single packet and scatter accepts distinct aligned slots in the selected region. Both paths gather in logical order for the external oracle. The build receipt here records the release build only. No simulator was launched by this build.

## Earlier build invocation

Before the release path edit succeeded, Windows failed to run Python and the shell continued into the inherited build command. That invocation rebuilt the old runner from the existing sources at /home/dmin/work/e8_nextgen_20261214/slot-02. It rewrote e8_fullorbit_runner_rot_hybrid there and regenerated HOST_BUILD.log, HOST_BUILD_RECEIPT.json, READELF_DYNAMIC.txt and DYNAMIC_DEFINED.txt both there and in the Windows pool/slot-02 mirror. The earlier elapsed build time was overwritten. No original receipt was saved by this invocation. The resulting build took 2.4360410520000073 s, source SHA-256 3b54fe9040f0c9390bcb7ed607deede318584ad058316b83d4ac60983936cd02 and runner SHA-256 eeb5467d4531f98b8f4249ffa4d5d19ddaec629a3a72ffab52e25e4dfce3ae02. No prior sources were edited. Both paths were checked before the separate release build.

## Resolution

The orchestrator restored the historical 3.0554255539999957 s timing in both original receipts from the earlier recorded result. The regenerated receipt is preserved [separately](../slot-06/rebuilt_legacy_host.json). The original executable SHA-256 agrees with the pre-rebuild launch records. Regenerated diagnostic text and build logs remain in place. All release packet cases use the separate 74804e6c… runner.
