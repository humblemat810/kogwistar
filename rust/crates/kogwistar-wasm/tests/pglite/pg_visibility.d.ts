import { P as PGliteInterface } from '../interface-CE0YfSSO.js';

declare const pg_visibility: {
    name: string;
    setup: (_pg: PGliteInterface, _emscriptenOpts: any) => Promise<{
        bundlePath: URL;
    }>;
};

export { pg_visibility };
