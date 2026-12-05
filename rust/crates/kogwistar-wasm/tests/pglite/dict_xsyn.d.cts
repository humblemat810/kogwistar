import { P as PGliteInterface } from '../interface-CE0YfSSO.cjs';

declare const dict_xsyn: {
    name: string;
    setup: (_pg: PGliteInterface, _emscriptenOpts: any) => Promise<{
        bundlePath: URL;
    }>;
};

export { dict_xsyn };
