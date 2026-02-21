from nemo_microservices.data_designer.essentials import (
    CategorySamplerParams,
    DataDesignerConfigBuilder,
    InferenceParameters,
    LLMTextColumnConfig,
    ModelConfig,
    NeMoDataDesignerClient,
    PersonSamplerParams,
    SamplerColumnConfig,
    SamplerType,
    SubcategorySamplerParams,
    UniformSamplerParams,
)

import time
import pandas as pd


# Connect to NVIDIA Data Designer


data_designer_client = NeMoDataDesignerClient(
    base_url="https://ai.api.nvidia.com/v1/nemo/dd",
    default_headers={"Authorization": "Bearer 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"}
)


#  Model Configuration


model_alias = "hardware-model"

model_configs = [
    ModelConfig(
        alias=model_alias,
        model="openai/gpt-oss-20b",
        inference_parameters=InferenceParameters(
            temperature=0.6,
            top_p=0.95,
            max_tokens=2048,
        ),
    )
]

config_builder = DataDesignerConfigBuilder(model_configs)


#  Electronics Category ONLY

config_builder.add_column(
    SamplerColumnConfig(
        name="product_category",
        sampler_type=SamplerType.CATEGORY,
        params=CategorySamplerParams(
            values=["Electronics"],   # Restricted to Electronics
        ),
    )
)


#  Hardware Subcategories ONLY


config_builder.add_column(
    SamplerColumnConfig(
        name="product_subcategory",
        sampler_type=SamplerType.SUBCATEGORY,
        params=SubcategorySamplerParams(
            category="product_category",
            values={
                "Electronics": [
                    "Microcontrollers",
                    "Sensors",
                    "Development Boards",
                    "Power Supplies",
                    "PCB Boards",
                    "Embedded Systems",
                    "IoT Modules",
                    "Actuators",
                    "Robotics Components",
                    "Circuit Components",
                ],
            },
        ),
    )
)


#  Other Structured Columns


config_builder.add_column(
    SamplerColumnConfig(
        name="target_age_range",
        sampler_type=SamplerType.CATEGORY,
        params=CategorySamplerParams(
            values=["18-25", "25-35", "35-50", "50+"]
        ),
    )
)

config_builder.add_column(
    SamplerColumnConfig(
        name="customer",
        sampler_type=SamplerType.PERSON,
        params=PersonSamplerParams(age_range=[18, 65]),
    )
)

config_builder.add_column(
    SamplerColumnConfig(
        name="number_of_stars",
        sampler_type=SamplerType.UNIFORM,
        params=UniformSamplerParams(low=1, high=5),
        convert_to="int",
    )
)

config_builder.add_column(
    SamplerColumnConfig(
        name="review_style",
        sampler_type=SamplerType.CATEGORY,
        params=CategorySamplerParams(
            values=["brief", "detailed", "technical", "structured with bullet points"],
            weights=[2, 2, 2, 1],
        ),
    )
)


# Generate Hardware Product Name


config_builder.add_column(
    LLMTextColumnConfig(
        name="product_name",
        prompt=(
            "Generate a realistic hardware electronics product name "
            "for a product in the '{{ product_subcategory }}' category. "
            "The target customer age range is {{ target_age_range }}. "
            "Respond ONLY with the product name."
        ),
        system_prompt=(
            "You generate professional hardware electronics product names. "
            "Do not add quotes. Only output the product name."
        ),
        model_alias=model_alias,
    )
)


#   Generate Technical Review


config_builder.add_column(
    LLMTextColumnConfig(
        name="customer_review",
        prompt=(
            "You are {{ customer.first_name }}, a {{ customer.age }} year old "
            "hardware enthusiast from {{ customer.city }}. "
            "You purchased '{{ product_name }}' and rated it "
            "{{ number_of_stars }} stars. "
            "Write a {{ review_style }} review focusing on hardware performance, "
            "build quality, compatibility, and technical usability."
        ),
        model_alias=model_alias,
    )
)


#  Generate Dataset


all_rows = []

for i in range(10):  # 10 batches
    print("Batch:", i + 1)

    preview = data_designer_client.preview(config_builder, num_records=20)
    df = preview.dataset.copy()
    df["batch_id"] = i + 1
    all_rows.append(df)

    time.sleep(5)

final_df = pd.concat(all_rows, ignore_index=True)

output_file = "sheets/hardware_electronics_reviews_dataset.xlsx"
final_df.to_excel(output_file, index=False)

print(f"Dataset successfully written to {output_file}")
