import { P as PGliteInterface } from '../interface-CE0YfSSO.js';

declare const pgcrypto: {
    name: string;
    setup: (_pg: PGliteInterface, _emscriptenOpts: any) => Promise<{
        bundlePath: URL;
    }>;
};

export { pgcrypto };
