import { P as PGliteInterface } from '../interface-CE0YfSSO.cjs';

declare const uuid_ossp: {
    name: string;
    setup: (_pg: PGliteInterface, _emscriptenOpts: any) => Promise<{
        bundlePath: URL;
    }>;
};

export { uuid_ossp };
