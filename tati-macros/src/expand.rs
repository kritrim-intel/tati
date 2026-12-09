//! The expansion of `#[tool]`, on `proc_macro2` types so it can be tested without a compiler
//! plugin.

use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::spanned::Spanned;
use syn::{
    Attribute, Error, Expr, ExprLit, FnArg, Ident, ItemFn, Lit, Meta, Pat, PatType, Result, Type,
    Visibility,
};

/// What the attribute says: `#[tool(name = "..", description = "..", approval = "..", crate = "..")]`.
#[derive(Default)]
struct Options {
    name: Option<String>,
    description: Option<String>,
    always_approve: bool,
    krate: Option<syn::Path>,
    struct_name: Option<syn::LitStr>,
}

fn options(attr: TokenStream) -> Result<Options> {
    let mut options = Options::default();
    let mut seen: Vec<String> = Vec::new();
    let parser = syn::meta::parser(|meta| {
        if let Some(key) = meta.path.get_ident() {
            let key = key.to_string();
            if seen.contains(&key) {
                return Err(meta.error(format!("`{key}` is given twice")));
            }
            seen.push(key);
        }
        let text = |meta: &syn::meta::ParseNestedMeta<'_>| -> Result<syn::LitStr> {
            meta.value()?.parse::<syn::LitStr>()
        };
        if meta.path.is_ident("name") {
            options.name = Some(text(&meta)?.value());
        } else if meta.path.is_ident("description") {
            options.description = Some(text(&meta)?.value());
        } else if meta.path.is_ident("approval") {
            let value = text(&meta)?;
            match value.value().as_str() {
                "always" => options.always_approve = true,
                "never" => {}
                _ => {
                    return Err(Error::new(
                        value.span(),
                        "`approval` is \"always\" or \"never\"",
                    ));
                }
            }
        } else if meta.path.is_ident("crate") {
            options.krate = Some(text(&meta)?.parse()?);
        } else if meta.path.is_ident("struct_name") {
            options.struct_name = Some(text(&meta)?);
        } else {
            return Err(meta.error(
                "unknown option; use `name`, `description`, `approval`, `struct_name` or `crate`",
            ));
        }
        Ok(())
    });
    syn::parse::Parser::parse2(parser, attr)?;
    Ok(options)
}

/// `#[serde(alias = ..)]` is refused: the schema lists only the main name, and the arguments are
/// validated against the schema before they are deserialized, so an alias could never be used.
fn refuse_alias(attr: &Attribute) -> Result<()> {
    if !attr.path().is_ident("serde") {
        return Ok(());
    }
    let mut found = None;
    // Other contents of the attribute are serde's to judge; ignore what does not parse.
    let _ = attr.parse_nested_meta(|meta| {
        if meta.path.is_ident("alias") {
            found = Some(meta.path.span());
        }
        if meta.input.peek(syn::Token![=]) {
            meta.value()?.parse::<Expr>()?;
        }
        Ok(())
    });
    match found {
        Some(span) => Err(Error::new(
            span,
            "`#[serde(alias = ..)]` is not supported on a tool parameter: the model sees one \
             name in the schema; use `rename`",
        )),
        None => Ok(()),
    }
}

/// A parameter of the function.
struct Param {
    ident: Ident,
    ty: Box<Type>,
    /// Attributes that go to the schema field: docs, `serde`, `schemars`.
    field_attrs: Vec<Attribute>,
    context: bool,
}

fn is_context_marker(attr: &Attribute) -> Result<bool> {
    if !attr.path().is_ident("tool") {
        return Ok(false);
    }
    let mut context = false;
    attr.parse_nested_meta(|meta| {
        if meta.path.is_ident("context") {
            context = true;
            Ok(())
        } else {
            Err(meta.error("the only option of a parameter is `#[tool(context)]`"))
        }
    })?;
    Ok(context)
}

fn param(arg: &mut FnArg) -> Result<Param> {
    let FnArg::Typed(PatType { attrs, pat, ty, .. }) = arg else {
        return Err(Error::new(
            arg.span(),
            "a tool cannot take `self`; write it as a free function",
        ));
    };
    let Pat::Ident(ident) = pat.as_ref() else {
        return Err(Error::new(
            pat.span(),
            "name every parameter (`city: String`); patterns cannot be tool parameters",
        ));
    };
    if ident.subpat.is_some() || ident.by_ref.is_some() {
        return Err(Error::new(ident.span(), "use a plain parameter name"));
    }
    let mut context = false;
    let mut field_attrs = Vec::new();
    for attr in attrs.drain(..) {
        if is_context_marker(&attr)? {
            context = true;
        } else if attr.path().is_ident("doc")
            || attr.path().is_ident("serde")
            || attr.path().is_ident("schemars")
        {
            refuse_alias(&attr)?;
            field_attrs.push(attr);
        } else {
            return Err(Error::new(
                attr.span(),
                "only doc comments, `#[serde(..)]`, `#[schemars(..)]` and `#[tool(context)]` \
                 are allowed on a tool parameter",
            ));
        }
    }
    if context && !matches!(ty.as_ref(), Type::Reference(_)) {
        return Err(Error::new(
            ty.span(),
            "a `#[tool(context)]` parameter has the type `&ToolContext`",
        ));
    }
    Ok(Param {
        ident: ident.ident.clone(),
        ty: ty.clone(),
        field_attrs,
        context,
    })
}

/// The doc comment of an item, up to its first `# ` heading.
fn doc_text(attrs: &[Attribute]) -> String {
    let mut lines = Vec::new();
    for attr in attrs {
        if !attr.path().is_ident("doc") {
            continue;
        }
        if let Meta::NameValue(nv) = &attr.meta
            && let Expr::Lit(ExprLit {
                lit: Lit::Str(text),
                ..
            }) = &nv.value
        {
            let line = text.value();
            if line.trim_start().starts_with("# ") {
                break;
            }
            lines.push(line.trim().to_owned());
        }
    }
    lines.join("\n").trim().to_owned()
}

fn pascal_case(name: &str) -> String {
    name.split(['_', '-'])
        .filter(|part| !part.is_empty())
        .map(|part| {
            let mut chars = part.chars();
            chars
                .next()
                .map(|first| first.to_ascii_uppercase().to_string() + chars.as_str())
                .unwrap_or_default()
        })
        .collect()
}

fn portable(name: &str) -> bool {
    (1..=64).contains(&name.len())
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
}

pub fn tool(attr: TokenStream, item: TokenStream) -> Result<TokenStream> {
    let options = options(attr)?;
    let mut function: ItemFn = syn::parse2(item).map_err(|e| {
        Error::new(
            e.span(),
            "`#[tool]` goes on an `async fn`, for example `async fn add(a: i64, b: i64) -> i64`",
        )
    })?;
    let sig_span = function.sig.span();
    if function.sig.asyncness.is_none() {
        return Err(Error::new(
            function.sig.fn_token.span,
            "a tool must be an `async fn`",
        ));
    }
    if !function.sig.generics.params.is_empty() || function.sig.generics.where_clause.is_some() {
        return Err(Error::new(
            function.sig.generics.span(),
            "a tool cannot be generic: the model needs one fixed schema",
        ));
    }
    if function.sig.variadic.is_some() {
        return Err(Error::new(sig_span, "a tool cannot be variadic"));
    }

    let ident = function.sig.ident.clone();
    let name = options
        .name
        .clone()
        .unwrap_or_else(|| ident.to_string().trim_start_matches("r#").to_owned());
    if !portable(&name) {
        return Err(Error::new(
            ident.span(),
            format!(
                "`{name}` is not a tool name every model accepts: use 1 to 64 ASCII letters, \
                 digits, `_` or `-` (or set `#[tool(name = \"..\")]`)"
            ),
        ));
    }
    let description = options
        .description
        .clone()
        .unwrap_or_else(|| doc_text(&function.attrs));
    if description.trim().is_empty() {
        return Err(Error::new(
            ident.span(),
            "a tool needs a description: add a doc comment (`/// Adds two numbers.`) or \
             `#[tool(description = \"..\")]`; the model reads it to choose the tool",
        ));
    }

    let mut params = Vec::new();
    for arg in &mut function.sig.inputs {
        params.push(param(arg)?);
    }
    if params.iter().filter(|p| p.context).count() > 1 {
        return Err(Error::new(
            sig_span,
            "at most one parameter can be `#[tool(context)]`",
        ));
    }

    let krate = options
        .krate
        .clone()
        .unwrap_or_else(|| syn::parse_quote!(::tati));
    let private = quote!(#krate::__private);
    let serde_path = format!("{}", quote!(#private::serde)).replace(' ', "");
    let schemars_path = format!("{}", quote!(#private::schemars)).replace(' ', "");

    let struct_name = match &options.struct_name {
        Some(lit) => syn::parse_str::<Ident>(&lit.value())
            .map_err(|_| Error::new(lit.span(), "`struct_name` must be a valid Rust identifier"))?,
        None => {
            let derived = pascal_case(ident.to_string().trim_start_matches("r#"));
            syn::parse_str::<Ident>(&derived)
                .map(|id| Ident::new(&id.to_string(), ident.span()))
                .map_err(|_| {
                    Error::new(
                        ident.span(),
                        format!(
                            "cannot derive a struct name from `{ident}`: set \
                             `#[tool(struct_name = \"..\")]`"
                        ),
                    )
                })?
        }
    };
    if struct_name == ident {
        return Err(Error::new(
            ident.span(),
            "the tool struct would have the same name as the function: rename one, or set \
             `#[tool(struct_name = \"..\")]`",
        ));
    }
    let vis: Visibility = function.vis.clone();
    let fields = params.iter().filter(|p| !p.context).map(|p| {
        let (attrs, ident, ty) = (&p.field_attrs, &p.ident, &p.ty);
        quote!(#(#attrs)* #ident: #ty,)
    });
    // Fresh locals, so a parameter named like the function (or `__ctx`) cannot shadow either.
    let locals: Vec<Ident> = (0..params.len())
        .map(|i| format_ident!("__arg{i}"))
        .collect();
    let bindings: Vec<TokenStream> = params
        .iter()
        .zip(&locals)
        .filter(|(p, _)| !p.context)
        .map(|(p, local)| {
            let field = &p.ident;
            quote!(#field: #local)
        })
        .collect();
    let arguments = params.iter().zip(&locals).map(|(p, local)| {
        if p.context {
            quote!(__ctx)
        } else {
            quote!(#local)
        }
    });
    let approval = options.always_approve.then(|| {
        quote! {
            fn approval(&self) -> #krate::tool::Approval {
                #krate::tool::Approval::Always
            }
        }
    });
    let doc = format!("The `{name}` tool, made by `#[tool]` from [`{ident}`].");
    let call = quote!(#ident(#(#arguments),*).await);

    Ok(quote! {
        #function

        #[doc = #doc]
        #[derive(Clone, Copy, Debug, Default)]
        #vis struct #struct_name;

        const _: () = {
            #[derive(#private::serde::Deserialize, #private::schemars::JsonSchema)]
            #[serde(crate = #serde_path)]
            #[schemars(crate = #schemars_path, title = #name)]
            struct __Args {
                #(#fields)*
            }

            #[#private::async_trait]
            impl #krate::tool::Tool for #struct_name {
                fn name(&self) -> &str {
                    #name
                }

                fn description(&self) -> &str {
                    #description
                }

                fn parameters(&self) -> #private::serde_json::Value {
                    static SCHEMA: ::std::sync::OnceLock<#private::serde_json::Value> =
                        ::std::sync::OnceLock::new();
                    SCHEMA
                        .get_or_init(|| #krate::tool::schema_for::<__Args>())
                        .clone()
                }

                #approval

                async fn call(
                    &self,
                    __args: #private::serde_json::Value,
                    __ctx: &#krate::tool::ToolContext,
                ) -> ::std::result::Result<#krate::tool::ToolOutput, #krate::tool::ToolError> {
                    let __Args { #(#bindings),* } = #private::serde_json::from_value(__args)?;
                    #private::IntoToolResult::into_tool_result(#call)
                }
            }
        };
    })
}

#[cfg(test)]
mod tests {
    use quote::quote;

    use super::*;

    /// The message `#[tool(<attr>)]` gives for `item`, or `None` when it expands.
    fn error(attr: TokenStream, item: TokenStream) -> Option<String> {
        tool(attr, item).err().map(|e| e.to_string())
    }

    fn says(attr: TokenStream, item: TokenStream, expected: &str) {
        let message = error(attr, item).expect("a compile error");
        assert!(message.contains(expected), "{message:?} lacks {expected:?}");
    }

    #[test]
    fn a_good_function_expands() {
        assert!(
            error(
                quote!(),
                quote!(
                    /// Adds.
                    async fn add(a: i64, b: i64) -> i64 {
                        a + b
                    }
                )
            )
            .is_none()
        );
    }

    #[test]
    fn a_sync_function_is_refused() {
        says(
            quote!(),
            quote!(
                /// Adds.
                fn add(a: i64) -> i64 {
                    a
                }
            ),
            "must be an `async fn`",
        );
    }

    #[test]
    fn a_missing_description_is_refused_and_an_attribute_fixes_it() {
        says(
            quote!(),
            quote!(
                async fn add(a: i64) -> i64 {
                    a
                }
            ),
            "needs a description",
        );
        says(
            quote!(),
            quote!(
                ///
                async fn add(a: i64) -> i64 {
                    a
                }
            ),
            "needs a description",
        );
        assert!(
            error(
                quote!(description = "Adds."),
                quote!(
                    async fn add(a: i64) -> i64 {
                        a
                    }
                )
            )
            .is_none()
        );
    }

    #[test]
    fn a_heading_ends_the_description() {
        let text = doc_text(&[
            syn::parse_quote!(#[doc = " Adds."]),
            syn::parse_quote!(#[doc = " # Errors"]),
            syn::parse_quote!(#[doc = " Never."]),
        ]);
        assert_eq!(text, "Adds.");
    }

    #[test]
    fn generics_self_and_patterns_are_refused() {
        says(
            quote!(),
            quote!(
                /// A.
                async fn f<T>(a: T) {}
            ),
            "cannot be generic",
        );
        says(
            quote!(),
            quote!(
                /// A.
                async fn f(&self) {}
            ),
            "cannot take `self`",
        );
        says(
            quote!(),
            quote!(
                /// A.
                async fn f((a, b): (i64, i64)) {}
            ),
            "name every parameter",
        );
    }

    #[test]
    fn bad_names_options_and_attributes_are_refused() {
        says(
            quote!(name = "has space"),
            quote!(
                /// A.
                async fn f() {}
            ),
            "not a tool name",
        );
        says(
            quote!(colour = "red"),
            quote!(
                /// A.
                async fn f() {}
            ),
            "unknown option",
        );
        says(
            quote!(approval = "sometimes"),
            quote!(
                /// A.
                async fn f() {}
            ),
            "\"always\" or \"never\"",
        );
        says(
            quote!(),
            quote!(
                /// A.
                async fn f(#[inline] a: i64) {}
            ),
            "only doc comments",
        );
        says(
            quote!(),
            quote!(
                /// A.
                async fn f(#[tool(context)] a: &C, #[tool(context)] b: &C) {}
            ),
            "at most one",
        );
        says(
            quote!(),
            quote!(
                /// A.
                async fn f(#[tool(context)] a: i64) {}
            ),
            "`&ToolContext`",
        );
    }

    #[test]
    fn repeated_options_are_refused() {
        says(
            quote!(approval = "always", approval = "never"),
            quote!(
                /// A.
                async fn f() {}
            ),
            "`approval` is given twice",
        );
    }

    #[test]
    fn a_serde_alias_is_refused() {
        says(
            quote!(),
            quote!(
                /// A.
                async fn f(#[serde(alias = "old")] a: String) {}
            ),
            "alias",
        );
        assert!(
            error(
                quote!(),
                quote!(
                    /// A.
                    async fn f(#[serde(rename = "b", default)] a: String) {}
                )
            )
            .is_none()
        );
    }

    #[test]
    fn struct_names_that_cannot_work_are_refused() {
        says(
            quote!(),
            quote!(
                /// A.
                async fn _123() {}
            ),
            "cannot derive a struct name",
        );
        says(
            quote!(),
            quote!(
                /// A.
                async fn Lookup() {}
            ),
            "same name as the function",
        );
        says(
            quote!(struct_name = "not valid"),
            quote!(
                /// A.
                async fn f() {}
            ),
            "valid Rust identifier",
        );
        assert!(
            error(
                quote!(struct_name = "Mine"),
                quote!(
                    /// A.
                    async fn _123() {}
                )
            )
            .is_none()
        );
    }

    #[test]
    fn something_that_is_not_a_function_is_refused() {
        says(
            quote!(),
            quote!(
                struct S;
            ),
            "goes on an `async fn`",
        );
    }

    #[test]
    fn the_struct_is_named_after_the_function() {
        assert_eq!(pascal_case("get_weather"), "GetWeather");
        assert_eq!(pascal_case("fails"), "Fails");
    }
}
