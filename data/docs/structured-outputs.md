# Reliable structured outputs from LLMs

Free-form text is hard to consume from code, so ask the model for JSON that follows a schema. Define the schema once as a Pydantic model, generate its JSON schema, and pass it to the model server's constrained-decoding option when available. Constrained decoding makes syntactically invalid JSON very unlikely, but it does not guarantee the content is correct.

Always validate the response on your side. If validation fails, retry once with the validation error appended to the conversation so the model can repair its own output. Cap the number of attempts and return a clear error afterwards rather than looping.

Grounding checks matter as much as schema checks in retrieval-augmented generation. Require citations for every answerable response and verify that each cited chunk ID was actually part of the retrieved context. Allow the model to say the question is unanswerable instead of forcing a guess.

Network calls to the model can fail independently of output quality, so wrap them in retries with exponential backoff and do not retry client errors.
