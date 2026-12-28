// SculptForge - open source digital sculpting
// SPDX-License-Identifier: GPL-3.0-or-later
//
// A dab with a rule of its own on the graphics card (render/RuleShader.h), place by place beside the rule itself (ScreenSculpt::Rule::offset): how far each place
// goes, and which way the surface faces there after it (OnMesh::take). Every rule that names a part of the shader stands in cases(); those of the brushes
// (ScreenSculpt::ruleOf) are found by themselves, and a part nobody here asks for is an error.
#include "core/BrushAlpha.h"
#include "core/ScreenAlpha.h"
#include "core/ScreenSculpt.h"
#include "core/Sculpt.h"
#include "core/StampPack.h"
#include "core/Stencil.h"
#include "render/DabShader.h"
#include "render/GL.h"
#include "render/RuleShader.h"
#include "render/StampShader.h"

#include <SDL3/SDL.h>
#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <set>
#include <string>
#include <vector>

using namespace sf;

namespace {

constexpr int kSide = 200;
constexpr float kPixels = 240.0f; // of the brush's radius, for the bar: .05 of a pixel

const char* kVS = R"(#version 330 core
void main() {
    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
)";
const char* kRows = R"(
uniform sampler2D uRows;
vec4 stampRow(int i) { return texelFetch(uRows, ivec2(i, 0), 0); }
)";
const char* kMain = R"(
uniform sampler2D uAt, uFrom, uNormal;
uniform sampler2D uDab;
uniform int uWhat;
out vec4 fragColor;
vec4 D(int k) { return texelFetch(uDab, ivec2(k, 0), 0); }
void main() {
    ivec2 i = ivec2(gl_FragCoord.xy);
    vec3 at = texelFetch(uAt, i, 0).xyz, from = texelFetch(uFrom, i, 0).xyz, n = texelFetch(uNormal, i, 0).xyz, was = at;
    vec3 t1 = normalize(cross(n, abs(n.x) < 0.9 ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 1.0, 0.0))), t2 = cross(n, t1), f1 = t1, f2 = t2;
    ruleMove(at, t1, t2, from, f1, f2, 1.0, RuleDab(D(0), D(1), D(2), D(3), D(4), D(5), D(6), D(7)));
    fragColor = vec4(uWhat == 0 ? at - was : normalize(cross(t1, t2)), 1.0);
}
)";

GLuint link(const std::string& fs) {
    const auto compile = [](GLenum type, const std::string& text) {
        const GLuint s = gl::CreateShader(type);
        const char* src = text.c_str();
        gl::ShaderSource(s, 1, &src, nullptr);
        gl::CompileShader(s);
        GLint ok = 0;
        gl::GetShaderiv(s, GL_COMPILE_STATUS, &ok);
        if (!ok) {
            char log[2000] = "";
            gl::GetShaderInfoLog(s, sizeof(log), nullptr, log);
            std::printf("%s\n", log);
        }
        return s;
    };
    const GLuint p = gl::CreateProgram();
    gl::AttachShader(p, compile(GL_VERTEX_SHADER, kVS));
    gl::AttachShader(p, compile(GL_FRAGMENT_SHADER, fs));
    gl::LinkProgram(p);
    GLint ok = 0;
    gl::GetProgramiv(p, GL_LINK_STATUS, &ok);
    return ok ? p : 0;
}

void floats(int unit, GLuint tex, int w, int h, const glm::vec4* px) {
    gl::ActiveTexture(GLenum(GL_TEXTURE0 + unit));
    gl::BindTexture(GL_TEXTURE_2D, tex);
    gl::TexImage2D(GL_TEXTURE_2D, 0, GLint(GL_RGBA32F), w, h, 0, GL_RGBA, GL_FLOAT, px);
    gl::TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GLint(GL_NEAREST));
    gl::TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GLint(GL_NEAREST));
}

struct Case {
    std::string name;
    BrushType brush = BrushType::Standard;
    std::shared_ptr<const ScreenSculpt::Rule> rule;
    float focal = 0.0f;
    bool invert = false, wrong = false; // (wrong on purpose: the card is given a dab a twentieth wider)
    float behind = 0.0f;                // a thin sheet's far wall, of the radius (OnMesh::farBehind)
};

std::shared_ptr<const BrushAlpha> named(const char* name, int across = 1, int down = 1) {
    BrushAlpha a;
    if (!BrushAlpha::builtin(name, a)) return nullptr;
    a.tileX = across, a.tileY = down;
    return std::make_shared<BrushAlpha>(std::move(a));
}

std::shared_ptr<const Stencil> stencil(bool tile, bool outside) {
    Image img;
    img.width = 600, img.height = 400, img.rgba.resize(size_t(600) * 400 * 4);
    for (int y = 0; y < 400; ++y)
        for (int x = 0; x < 600; ++x) {
            uint8_t* p = img.rgba.data() + (size_t(y) * 600 + size_t(x)) * 4;
            p[0] = uint8_t(x * 255 / 600), p[1] = (x / 40 + y / 40) % 2 ? 230 : 20, p[2] = uint8_t(y * 255 / 400), p[3] = uint8_t(200 + x % 55);
        }
    auto s = std::make_shared<Stencil>();
    s->set(std::move(img), "checks", "");
    s->size = 0.4f, s->angle = 0.4f, s->tile = tile, s->outsideSculpts = outside;
    return s;
}

std::vector<Case> cases() {
    std::vector<Case> all;
    const auto stamp = [&](const char* name, BrushType brush, float focal, std::shared_ptr<const BrushAlpha> a, float width, std::shared_ptr<const Stencil> s, bool invert = false, bool wrong = false) {
        ScreenSculpt::Dab d;
        d.radius = kPixels;
        const glm::mat4 vp = glm::perspective(0.5f, 1.0f, 0.1f, 10.0f) * glm::lookAt(glm::vec3(0.0f, 0.0f, 3.0f), glm::vec3(0.0f), glm::vec3(0.0f, 1.0f, 0.0f));
        shapeDab(d, {std::move(a), glm::normalize(glm::vec3(0.5f, 1.0f, 0.1f)), width, std::move(s), vp, 1.0f}, 1200.0f);
        all.push_back({name, brush, d.rule, focal, invert, wrong});
    };
    stamp("alpha", BrushType::Standard, 0.0f, named("scales"), 1.0f, nullptr);
    stamp("alpha, carved", BrushType::Standard, 0.0f, named("scales"), 1.0f, nullptr, true);
    stamp("alpha, soft", BrushType::Standard, 0.6f, named("scales"), 1.0f, nullptr);
    stamp("alpha, hard", BrushType::Standard, -0.4f, named("scales"), 1.0f, nullptr);
    stamp("Roll's tile", BrushType::Standard, -1.0f, named("scales"), 0.6f, nullptr);
    stamp("tiled", BrushType::Standard, 0.0f, named("scales", 3, 2), 1.0f, nullptr);
    stamp("Stencil", BrushType::Standard, 0.0f, nullptr, 1.0f, stencil(false, false));
    stamp("Stencil, open outside", BrushType::Standard, 0.0f, nullptr, 1.0f, stencil(false, true));
    stamp("alpha and Stencil", BrushType::Standard, 0.0f, named("scales"), 1.0f, stencil(true, false));
    for (const BrushType b : {BrushType::Clay, BrushType::Flatten, BrushType::Trim, BrushType::Crease, BrushType::Pinch, BrushType::SharpCrease}) stamp("alpha", b, 0.0f, named("scales"), 1.0f, nullptr);
    stamp("wrong on purpose", BrushType::Standard, 0.0f, named("scales"), 1.0f, nullptr, false, true);
    for (int b = 0; b < int(BrushType::Count); ++b)
        if (const ScreenSculpt::Rule* r = ScreenSculpt::ruleOf(BrushType(b)))
            for (const float focal : {0.0f, -0.5f, 0.5f})
                for (const bool invert : {false, true})
                    for (const float behind : {0.0f, 0.3f}) all.push_back({"its own", BrushType(b), std::shared_ptr<const ScreenSculpt::Rule>(r, [](const ScreenSculpt::Rule*) {}), focal, invert, false, behind});
    return all;
}

int run() {
    int bad = 0;
    const auto check = [&](bool ok, const char* what) { if (!ok) ++bad, std::printf("  FAILED %s\n", what); };
    const GLuint prog = link(std::string("#version 330 core\n#define RULE_STAMP\n") + kRows + kStampSH + kDabSH + kRuleSH + kMain);
    // (without the stamp's part it needs no buffer texture: for cards that have none)
    if (!prog || !link(std::string("#version 330 core\n") + kDabSH + kRuleSH + kMain)) return std::printf("a shader does not link\n"), 1;
    GLuint vao = 0, fbo = 0, target = 0, tex[5], grey = 0, greys = 0;
    gl::GenVertexArrays(1, &vao), gl::BindVertexArray(vao);
    gl::GenTextures(1, &target), gl::GenTextures(5, tex), gl::GenTextures(1, &grey), gl::GenBuffers(1, &greys);
    floats(0, target, kSide, kSide, nullptr);
    gl::GenFramebuffers(1, &fbo), gl::BindFramebuffer(GL_FRAMEBUFFER, fbo);
    gl::FramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, target, 0);
    gl::Viewport(0, 0, kSide, kSide), gl::Disable(GL_DEPTH_TEST);
    GLint most = 0;
    gl::GetIntegerv(GL_MAX_TEXTURE_BUFFER_SIZE, &most);

    // Places on a ground with folds, some way through a stroke: `from` is where each was, the normals lean.
    const glm::vec3 center(0.05f, -0.03f, 0.1f), N = glm::normalize(glm::vec3(0.2f, 0.1f, 1.0f));
    const float r = 0.2f;
    std::vector<glm::vec4> at, from, normal;
    for (int i = 0; i < kSide * kSide; ++i) {
        const float a = float(i) * 2.39996323f, far = 1.45f * r * std::sqrt(float(i) / float(kSide * kSide)), wave = std::sin(40.0f * far * std::cos(a));
        const glm::vec3 x = center + glm::vec3(far * std::cos(a), far * std::sin(a), 0.12f * r * wave - 0.03f * r), n = glm::normalize(N + 0.5f * glm::vec3(std::sin(a * 3.0f), std::cos(a * 5.0f), 0.0f));
        at.emplace_back(x, 0.0f), from.emplace_back(x - N * (0.03f * r * (1.0f + wave)), 0.0f), normal.emplace_back(n, 0.0f);
    }
    floats(1, tex[0], kSide, kSide, at.data()), floats(2, tex[1], kSide, kSide, from.data()), floats(3, tex[2], kSide, kSide, normal.data());

    std::set<int> asked;
    for (const Case& c : cases()) {
        DabParams p;
        p.center = center, p.viewDir = glm::vec3(0.0f, 0.0f, -1.0f), p.radius = r, p.strength = 0.7f, p.focal = c.focal, p.invert = c.invert, p.strokeDelta = glm::vec3(0.3f, 0.1f, 0.0f);
        ScreenSculpt::OnMesh d;
        d.kernel = PlaneKernel::forDab(c.brush, p, N, center + N * (0.02f * r)), d.share = 0.8f, d.rule = c.rule.get(), d.farBehind = c.behind * r;
        std::vector<uint32_t> who(at.size());
        std::vector<glm::vec3> places(at.begin(), at.end()), leans(normal.begin(), normal.end());
        std::vector<float> edges(at.size(), 0.01f);
        for (size_t i = 0; i < who.size(); ++i) who[i] = uint32_t(i);
        d.rule->onPlane(d, {.points = who, .places = places, .normals = leans, .weights = {}, .edges = d.rule->edges ? std::span<const float>(edges) : std::span<const float>(), .dense = who.size(), .one = 4, .other = 4});
        StampPack pack;
        std::array<glm::vec4, 8> eight;
        const bool named = ScreenSculpt::packedRule(d, eight, pack, size_t(most));
        const std::string name = std::string(brushName(c.brush)) + ", " + c.name + (c.invert ? " inverted" : "");
        if (!named) {
            std::printf("%-40s no part: the processor moves it\n", name.c_str());
            check(c.name == "its own", "a stamp has a part"); // (a brush's own rule may have none yet)
            continue;
        }
        asked.insert(int(eight[7].x));
        if (c.wrong) eight[0].w *= 1.05f, eight[5].w /= 1.05f;
        const std::vector<glm::vec4> rows = pack.rows().empty() ? std::vector<glm::vec4>(1) : pack.rows();
        const std::vector<uint16_t> values = pack.values().empty() ? std::vector<uint16_t>(1) : pack.values();
        floats(4, tex[3], int(rows.size()), 1, rows.data());
        gl::BindBuffer(GL_TEXTURE_BUFFER, greys);
        gl::BufferData(GL_TEXTURE_BUFFER, GLsizeiptr(values.size() * sizeof(uint16_t)), values.data(), GL_STATIC_DRAW);
        gl::ActiveTexture(GLenum(GL_TEXTURE0 + 5)), gl::BindTexture(GL_TEXTURE_BUFFER, grey), gl::TexBuffer(GL_TEXTURE_BUFFER, GL_R16UI, greys);
        gl::UseProgram(prog);
        const char* const units[] = {"uAt", "uFrom", "uNormal", "uRows", "uStampGrey", "uDab"};
        for (int k = 0; k < 6; ++k) gl::Uniform1i(gl::GetUniformLocation(prog, units[k]), k + 1);
        floats(6, tex[4], 8, 1, eight.data());
        std::vector<glm::vec4> by(at.size()), turned(at.size());
        for (int what = 0; what < 2; ++what) {
            gl::Uniform1i(gl::GetUniformLocation(prog, "uWhat"), what);
            gl::DrawArrays(GL_TRIANGLES, 0, 3);
            gl::ReadPixels(0, 0, kSide, kSide, GL_RGBA, GL_FLOAT, (what ? turned : by).data());
        }
        float apart = 0.0f, farthest = 0.0f;
        std::vector<float> degrees;
        for (size_t i = 0; i < at.size(); ++i) {
            ScreenSculpt::Point q{glm::vec3(at[i]), glm::vec3(from[i]), glm::vec3(normal[i]), 1.0f};
            glm::vec3 want(0.0f);
            if (!d.offset(q, want)) want = glm::vec3(0.0f);
            apart = std::max(apart, glm::distance(glm::vec3(by[i]), want) / r * kPixels), farthest = std::max(farthest, glm::length(want) / r * kPixels);
            q.note = 0.0f;
            if (d.take(q, true)) degrees.push_back(glm::degrees(std::acos(std::clamp(glm::dot(q.normal, glm::vec3(turned[i])), -1.0f, 1.0f))));
        }
        std::sort(degrees.begin(), degrees.end());
        const float half = degrees.empty() ? 0.0f : degrees[degrees.size() / 2], most99 = degrees.empty() ? 0.0f : degrees[size_t(float(degrees.size() - 1) * 0.99f)];
        std::printf("%-40s farthest %.3f px, apart %.4f px; the surface turns apart %.2f degrees (99 of 100: %.2f), %zu places\n", name.c_str(), double(farthest), double(apart), double(half), double(most99), degrees.size());
        check(farthest > 1.0f, "it moves something");
        if (c.wrong) check(apart > 0.05f, "a dab a twentieth wider is told");
        else check(apart < 0.05f, "it goes where the rule sends it, to .05 px");
        if (!c.wrong) check(half < 1.0f, "the surface turns as it does on the processor");
    }
    for (const float part : {ScreenSculpt::Rule::kPartStamp, ScreenSculpt::Rule::kPartLayer, ScreenSculpt::Rule::kPartClayBlock}) check(asked.count(int(part)) == 1, "every part of the shader is asked for"); // (Inflate joins with its brush)
    check(gl::GetError() == GL_NO_ERROR, "no GL error");
    std::printf("%d failed\n", bad);
    return bad ? 1 : 0;
}

} // namespace

int main(int, char**) {
    if (!SDL_Init(SDL_INIT_VIDEO)) return std::fprintf(stderr, "SDL: %s\n", SDL_GetError()), 2;
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 3);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 3);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, SDL_GL_CONTEXT_PROFILE_CORE);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_FLAGS, SDL_GL_CONTEXT_FORWARD_COMPATIBLE_FLAG);
    SDL_Window* window = SDL_CreateWindow("rule_shader", 64, 64, SDL_WINDOW_OPENGL | SDL_WINDOW_HIDDEN);
    SDL_GLContext context = window ? SDL_GL_CreateContext(window) : nullptr;
    if (!context) return std::fprintf(stderr, "OpenGL: %s\n", SDL_GetError()), 2;
    SDL_GL_MakeCurrent(window, context);
    if (const char* missing = gl::load([](const char* n) { return reinterpret_cast<gl::GenericProc>(SDL_GL_GetProcAddress(n)); })) return std::fprintf(stderr, "no %s\n", missing), 2;
    std::printf("%s\n", reinterpret_cast<const char*>(gl::GetString(GL_RENDERER)));
    const int code = run();
    SDL_GL_DestroyContext(context);
    SDL_DestroyWindow(window);
    SDL_Quit();
    return code;
}
