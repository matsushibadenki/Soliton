// Exercise the native token and continuous-input interfaces on the same Metal model.
#include "ggml-backend.h"
#include "llama.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

constexpr int batch_limit = 8;
using Context = std::unique_ptr<llama_context, decltype(&llama_free)>;
using Batch = std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)>;

void check(bool ok, const char * message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

Context make_context(llama_model * model, bool return_embeddings) {
    auto options = llama_context_default_params();
    options.n_ctx = 128;
    options.n_batch = batch_limit;
    options.n_ubatch = batch_limit;
    options.n_seq_max = 1;
    options.n_threads = options.n_threads_batch = 4;
    options.embeddings = return_embeddings;
    options.pooling_type = LLAMA_POOLING_TYPE_NONE;
    Context context(llama_init_from_model(model, options), llama_free);
    check(bool(context), "Cannot initialize the Metal inference context");
    return context;
}

void decode(llama_context * context, llama_batch_ext * batch, int output) {
    check(output >= 0 && llama_batch_ext_set_output_logits(batch, output, true),
          "Cannot mark the output row");
    check(llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch) == 0,
          "llama.cpp decode failed");
    llama_synchronize(context);
}

std::vector<float> read_floats(const float * samples, int count) {
    check(samples && count > 0, "The model did not return the requested output");
    std::vector<float> values(samples, samples + count);
    check(std::all_of(values.begin(), values.end(), [](float n) { return std::isfinite(n); }),
          "The model returned non-finite output");
    return values;
}

std::vector<float> hidden_for_prompt(llama_model * model, const llama_token * tokens, int count) {
    auto context = make_context(model, true);
    Batch batch(llama_batch_ext_init(context.get()), llama_batch_ext_free);
    check(bool(batch), "Cannot allocate the prompt batch");
    for (int i = 0; i < count; ++i) {
        const llama_pos position = i;
        check(llama_batch_ext_add_token(batch.get(), 0, tokens[i]) == i &&
                  llama_batch_ext_set_pos(batch.get(), i, &position),
              "Cannot add prompt token");
    }
    decode(context.get(), batch.get(), count - 1);
    return read_floats(llama_get_embeddings_ith(context.get(), -1), llama_model_n_embd_out(model));
}

std::vector<float> logits_after_latent(llama_model * model, const std::vector<float> & latent,
                                      llama_token continuation, int vocabulary_size) {
    auto context = make_context(model, false);
    Batch batch(llama_batch_ext_init(context.get()), llama_batch_ext_free);
    check(bool(batch), "Cannot allocate the latent batch");
    constexpr llama_pos first_position = 0;
    check(llama_batch_ext_add_embd(batch.get(), 0, {latent.data(), 1, latent.size()}) == 0 &&
              llama_batch_ext_set_pos(batch.get(), 0, &first_position),
          "Cannot add a continuous input row");
    decode(context.get(), batch.get(), 0);

    llama_batch_ext_clear(batch.get());
    constexpr llama_pos next_position = 1;
    check(llama_batch_ext_add_token(batch.get(), 0, continuation) == 0 &&
              llama_batch_ext_set_pos(batch.get(), 0, &next_position),
          "Cannot add the next text token after the continuous input");
    decode(context.get(), batch.get(), 0);
    return read_floats(llama_get_logits_ith(context.get(), -1), vocabulary_size);
}

void run(const char * path, int gpu_layers) {
    auto * metal = ggml_backend_dev_by_name("MTL0");
    check(metal && llama_supports_gpu_offload(), "Metal device MTL0 is unavailable");
    ggml_backend_dev_t devices[] = {metal, nullptr};
    auto parameters = llama_model_default_params();
    parameters.devices = devices;
    parameters.n_gpu_layers = gpu_layers;
    // Map the GGUF and skip extra CPU tensor repacking on this memory-limited probe.
    parameters.load_mode = LLAMA_LOAD_MODE_MMAP;
    parameters.use_extra_bufts = false;
    auto model = std::unique_ptr<llama_model, decltype(&llama_model_free)>(
        llama_model_load_from_file(path, parameters), llama_model_free);
    check(bool(model), "Cannot load the GGUF model");

    const auto * vocabulary = llama_model_get_vocab(model.get());
    const int vocabulary_size = llama_vocab_n_tokens(vocabulary);
    constexpr std::string_view prompt = "Record 42 is current.";
    std::array<llama_token, batch_limit> tokens{};
    const int count = llama_tokenize(vocabulary, prompt.data(), prompt.size(),
                                     tokens.data(), tokens.size(), true, false);
    check(count > 0 && count <= batch_limit, "The fixed prompt does not fit in the probe batch");

    auto hidden = hidden_for_prompt(model.get(), tokens.data(), count);
    check(hidden.size() == static_cast<size_t>(llama_model_n_embd_inp(model.get())),
          "The model's output and input widths differ");
    const auto measured = logits_after_latent(model.get(), hidden, tokens[count - 1], vocabulary_size);
    for (auto & value : hidden) {
        value = -value;
    }
    const auto control = logits_after_latent(model.get(), hidden, tokens[count - 1], vocabulary_size);
    double maximum_change = 0;
    for (size_t i = 0; i < measured.size(); ++i) {
        maximum_change = std::max(maximum_change, std::abs(double(measured[i]) - control[i]));
    }
    check(maximum_change > 1e-4, "Changing the latent did not affect the following token's logits");
    std::cout << "{\"inputTokens\":" << count << ",\"hiddenWidth\":" << hidden.size()
              << ",\"requestedMetalLayers\":" << gpu_layers << ",\"batch\":" << batch_limit
              << ",\"vocabulary\":" << vocabulary_size
              << ",\"maxContinuationLogitChange\":" << maximum_change << "}\n";
}

} // namespace

int main(int argc, char ** argv) {
    if (argc != 3) {
        std::cerr << "Usage: check-inkling-metal-interface MODEL.gguf METAL_LAYERS\n";
        return 2;
    }
    llama_backend_init();
    int status = 0;
    try {
        size_t consumed = 0;
        const int gpu_layers = std::stoi(argv[2], &consumed);
        check(consumed == std::string_view(argv[2]).size() && gpu_layers > 0 && gpu_layers <= 99,
              "Metal layer count must be an integer from 1 to 99");
        run(argv[1], gpu_layers);
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        status = 1;
    }
    llama_backend_free();
    return status;
}
