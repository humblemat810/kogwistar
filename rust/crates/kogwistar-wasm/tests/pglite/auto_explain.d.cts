import { P as PGliteInterface } from '../interface-CE0YfSSO.cjs';

declare const auto_explain: {
    name: string;
    setup: (_pg: PGliteInterface, _emscriptenOpts: any) => Promise<{
        bundlePath: URL;
    }>;
};

export { auto_explain };
